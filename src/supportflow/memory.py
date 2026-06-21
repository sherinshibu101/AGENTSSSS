import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

from redis import Redis
from redis.exceptions import RedisError
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.redis import RedisSaver

from supportflow.config import Settings
from supportflow.providers import EmbeddingProvider


@dataclass
class MemoryRecord:
    memory_id: str
    user_id: str
    content: str
    memory_type: str
    thread_id: str | None
    metadata: dict[str, Any]
    created_at: str
    embedding: list[float] | None = None


class MemoryStore(Protocol):
    backend: str

    def store(
        self,
        content: str,
        memory_type: str,
        user_id: str,
        thread_id: str | None,
        metadata: dict[str, Any],
    ) -> MemoryRecord: ...

    def retrieve(self, query: str, user_id: str, limit: int = 5) -> list[MemoryRecord]: ...


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _lexical_score(query: str, content: str) -> float:
    query_tokens, content_tokens = _tokens(query), _tokens(content)
    if not query_tokens or not content_tokens:
        return 0.0
    return len(query_tokens & content_tokens) / len(query_tokens | content_tokens)


def _cosine(left: list[float], right: list[float]) -> float:
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else 0.0


class InMemoryStore:
    backend = "memory"

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    def store(
        self,
        content: str,
        memory_type: str,
        user_id: str,
        thread_id: str | None,
        metadata: dict[str, Any],
    ) -> MemoryRecord:
        normalized = content.strip().casefold()
        existing = next(
            (record for record in self.records if record.user_id == user_id and record.content.casefold() == normalized),
            None,
        )
        if existing:
            return existing
        record = MemoryRecord(
            memory_id=str(uuid4()),
            user_id=user_id,
            content=content.strip(),
            memory_type=memory_type,
            thread_id=thread_id,
            metadata=metadata,
            created_at=datetime.now(UTC).isoformat(),
        )
        self.records.append(record)
        return record

    def retrieve(self, query: str, user_id: str, limit: int = 5) -> list[MemoryRecord]:
        records = [record for record in self.records if record.user_id == user_id]
        return sorted(records, key=lambda record: _lexical_score(query, record.content), reverse=True)[:limit]


class RedisMemoryStore:
    backend = "redis"

    def __init__(self, client: Redis, embeddings: EmbeddingProvider) -> None:
        self.client = client
        self.embeddings = embeddings

    def store(
        self,
        content: str,
        memory_type: str,
        user_id: str,
        thread_id: str | None,
        metadata: dict[str, Any],
    ) -> MemoryRecord:
        for record in self._records(user_id):
            if record.content.strip().casefold() == content.strip().casefold():
                return record
        record = MemoryRecord(
            memory_id=str(uuid4()),
            user_id=user_id,
            content=content.strip(),
            memory_type=memory_type,
            thread_id=thread_id,
            metadata=metadata,
            created_at=datetime.now(UTC).isoformat(),
            embedding=self.embeddings.embed(content, "RETRIEVAL_DOCUMENT"),
        )
        key = f"supportflow:memory:{record.memory_id}"
        self.client.set(key, json.dumps(asdict(record)))
        self.client.sadd(f"supportflow:memory:user:{user_id}", key)
        return record

    def retrieve(self, query: str, user_id: str, limit: int = 5) -> list[MemoryRecord]:
        records = self._records(user_id)
        if not records:
            return []
        query_embedding = self.embeddings.embed(query, "RETRIEVAL_QUERY")
        return sorted(
            records,
            key=lambda record: _cosine(query_embedding, record.embedding or []),
            reverse=True,
        )[:limit]

    def _records(self, user_id: str) -> list[MemoryRecord]:
        keys = list(self.client.smembers(f"supportflow:memory:user:{user_id}"))
        if not keys:
            return []
        values = self.client.mget(keys)
        return [MemoryRecord(**json.loads(value)) for value in values if value]


def build_memory_store(settings: Settings, embeddings: EmbeddingProvider) -> MemoryStore:
    if settings.redis_url:
        try:
            client = Redis.from_url(settings.redis_url, decode_responses=True)
            client.ping()
            return RedisMemoryStore(client, embeddings)
        except RedisError as exc:
            print(f"Redis unavailable; using process memory instead: {exc}")
    return InMemoryStore()


def build_checkpointer(settings: Settings):
    if settings.redis_url:
        try:
            saver = RedisSaver(redis_url=settings.redis_url)
            saver.setup()
            return saver
        except Exception as exc:
            print(f"Redis checkpointing unavailable; using process memory instead: {exc}")
    return InMemorySaver()

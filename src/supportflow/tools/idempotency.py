import json
from contextlib import contextmanager
from threading import Lock
from typing import Any, ContextManager, Iterator, Protocol

from redis import Redis
from redis.exceptions import RedisError

from supportflow.config import Settings


class IdempotencyStore(Protocol):
    backend: str

    def get(self, key: str) -> dict[str, Any] | None: ...

    def set(self, key: str, value: dict[str, Any]) -> None: ...

    def lock(self, key: str) -> ContextManager[None]: ...


class InMemoryIdempotencyStore:
    backend = "memory"

    def __init__(self) -> None:
        self.values: dict[str, dict[str, Any]] = {}
        self.locks: dict[str, Lock] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        return self.values.get(key)

    def set(self, key: str, value: dict[str, Any]) -> None:
        self.values[key] = value

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        lock = self.locks.setdefault(key, Lock())
        with lock:
            yield


class RedisIdempotencyStore:
    backend = "redis"

    def __init__(self, client: Redis) -> None:
        self.client = client

    def get(self, key: str) -> dict[str, Any] | None:
        value = self.client.get(f"supportflow:idempotency:{key}")
        return json.loads(value) if value else None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self.client.set(f"supportflow:idempotency:{key}", json.dumps(value))

    @contextmanager
    def lock(self, key: str) -> Iterator[None]:
        lock = self.client.lock(
            f"supportflow:idempotency-lock:{key}",
            timeout=60,
            blocking_timeout=15,
        )
        if not lock.acquire(blocking=True):
            raise TimeoutError("Could not acquire Jira idempotency lock")
        try:
            yield
        finally:
            lock.release()


def build_idempotency_store(settings: Settings) -> IdempotencyStore:
    if settings.redis_url:
        try:
            client = Redis.from_url(settings.redis_url, decode_responses=True)
            client.ping()
            return RedisIdempotencyStore(client)
        except RedisError as exc:
            print(f"Redis idempotency unavailable; using process memory instead: {exc}")
    return InMemoryIdempotencyStore()

from collections.abc import Iterable
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from supportflow.chunking import chunk_document
from supportflow.config import Settings
from supportflow.groq import GroqGenerationError
from supportflow.models import Citation, KnowledgeChunk, KnowledgeDocument
from supportflow.observability import Observability
from supportflow.providers import EmbeddingProvider, GenerationProvider


CONTEXT_PROMPT = """Create 2-3 concise contextual sentences for this support-policy chunk.
Mention its topic, applicable conditions, exclusions, version, and effective date when
available. Do not answer questions or invent facts.

TITLE: {title}
METADATA: {metadata}
FULL DOCUMENT:
{document}

CHUNK:
{chunk}
"""


class ContextualRAG:
    def __init__(
        self,
        settings: Settings,
        generator: GenerationProvider,
        embeddings: EmbeddingProvider,
        observability: Observability | None = None,
    ) -> None:
        self.settings = settings
        self.generator = generator
        self.embeddings = embeddings
        self.observability = observability or Observability(settings)
        if not settings.qdrant_url:
            raise ValueError("QDRANT_URL is required")
        self.backend = "qdrant"
        self.collection_name = settings.qdrant_collection
        self.qdrant = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=30,
        )
        self.context_generation_available = True

    @staticmethod
    def fallback_context(document: KnowledgeDocument) -> str:
        details = [f'This chunk comes from "{document.title}".']
        for key in ("version", "effective_date", "category", "risk_level", "related_policy_id"):
            if value := document.metadata.get(key):
                details.append(f"{key.replace('_', ' ').title()}: {value}.")
        return " ".join(details)

    def contextualize(self, document: KnowledgeDocument) -> list[KnowledgeChunk]:
        chunks = []
        for index, text in enumerate(chunk_document(document)):
            context = self.fallback_context(document)
            use_llm = (
                document.metadata.get("document_type") != "faq"
                and self.context_generation_available
            )
            if use_llm:
                try:
                    context = self.generator.generate(
                        CONTEXT_PROMPT.format(
                            title=document.title,
                            metadata=document.metadata,
                            document=document.content,
                            chunk=text,
                        ),
                        model=self.settings.groq_context_model or None,
                    )
                except GroqGenerationError as exc:
                    if not exc.retryable:
                        raise
                    self.context_generation_available = False
                    print("Groq context generation unavailable; using metadata context for remaining chunks.")
            chunks.append(KnowledgeChunk(
                chunk_id=f"{document.document_id}-{index:03d}",
                document_id=document.document_id,
                title=document.title,
                original_text=text,
                contextual_text=context.strip(),
                metadata=document.metadata,
            ))
        return chunks

    def index(self, documents: Iterable[KnowledgeDocument], replace: bool = False) -> int:
        chunks = [chunk for doc in documents for chunk in self.contextualize(doc)]
        prepared = [
            (chunk, self.embeddings.embed(chunk.embedding_text, "RETRIEVAL_DOCUMENT"))
            for chunk in chunks
        ]

        if not prepared:
            return 0
        self._index_qdrant(prepared, replace)
        return len(chunks)

    def _index_qdrant(
        self,
        prepared: list[tuple[KnowledgeChunk, list[float]]],
        replace: bool,
    ) -> None:
        exists = self.qdrant.collection_exists(self.collection_name)
        if replace and exists:
            self.qdrant.delete_collection(self.collection_name)
            exists = False
        if not exists:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=len(prepared[0][1]),
                    distance=models.Distance.COSINE,
                ),
            )

        points = []
        for chunk, embedding in prepared:
            payload = {
                "document_id": chunk.document_id,
                "title": chunk.title,
                "chunk_id": chunk.chunk_id,
                "document": chunk.embedding_text,
                "original_text": chunk.original_text,
                "contextual_text": chunk.contextual_text,
                **{key: str(value) for key, value in chunk.metadata.items()},
            }
            points.append(models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                vector=embedding,
                payload=payload,
            ))
        self.qdrant.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(self, query: str) -> list[Citation]:
        return self._search_qdrant(query)

    @staticmethod
    def _citation_excerpt(payload: dict[str, object]) -> str:
        # Retrieval context improves embeddings, but staff should see the clean source text.
        return str(payload.get("original_text") or payload.get("document", "")).strip()

    def _search_qdrant(self, query: str) -> list[Citation]:
        with self.observability.span(
            "qdrant.retrieve",
            run_type="retriever",
            inputs={"query": query},
            tags=["qdrant", "rag", "retrieval"],
            metadata={"collection": self.collection_name, "top_k": self.settings.top_k},
        ) as run:
            citations = self._query_qdrant(query)
            self.observability.finish(
                run,
                {
                    "result_count": len(citations),
                    "document_ids": [item.document_id for item in citations],
                    "distances": [item.distance for item in citations],
                },
            )
            return citations

    def _query_qdrant(self, query: str) -> list[Citation]:
        if not self.qdrant.collection_exists(self.collection_name):
            raise RuntimeError("Qdrant collection is empty. Run: python scripts/ingest.py")
        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=self.embeddings.embed(query, "RETRIEVAL_QUERY"),
            limit=self.settings.top_k,
            with_payload=True,
        )
        citations = []
        for point in response.points:
            payload = point.payload or {}
            citations.append(Citation(
                document_id=str(payload["document_id"]),
                title=str(payload["title"]),
                chunk_id=str(payload["chunk_id"]),
                excerpt=self._citation_excerpt(payload),
                distance=1.0 - float(point.score),
            ))
        return citations

    def count(self) -> int:
        if not self.qdrant.collection_exists(self.collection_name):
            return 0
        return self.qdrant.count(self.collection_name, exact=True).count

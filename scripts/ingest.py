from supportflow.config import get_settings
from supportflow.contextual_rag import ContextualRAG
from supportflow.gemini import GeminiEmbeddingProvider
from supportflow.groq import GroqGenerationProvider
from supportflow.loaders import load_knowledge_base
from supportflow.observability import Observability


def main() -> None:
    settings = get_settings()
    documents = load_knowledge_base(settings.data_path)
    observability = Observability(settings)
    generator = GroqGenerationProvider(settings, observability=observability)
    embeddings = GeminiEmbeddingProvider(settings, observability=observability)
    rag = ContextualRAG(settings, generator, embeddings, observability)
    with observability.workflow(
        tags=["supportflow", "ingestion"],
        metadata={"operation": "ingestion", "document_count": len(documents)},
    ):
        count = rag.index(documents, replace=True)
    print(f"Indexed {count} chunks from {len(documents)} documents.")


if __name__ == "__main__":
    main()

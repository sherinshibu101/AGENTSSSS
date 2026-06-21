from supportflow.chunking import chunk_document
from supportflow.models import KnowledgeDocument


def test_chunk_document_preserves_content() -> None:
    document = KnowledgeDocument(
        document_id="test", title="Test", content="First paragraph.\n\nSecond paragraph.\n\nThird."
    )
    chunks = chunk_document(document, max_chars=30)
    assert len(chunks) >= 2
    assert "\n\n".join(chunks) == document.content

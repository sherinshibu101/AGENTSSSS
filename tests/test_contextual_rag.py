from supportflow.contextual_rag import ContextualRAG


def test_citation_excerpt_uses_clean_original_text() -> None:
    payload = {
        "document": "Generated context.\n\nClean policy source.",
        "original_text": "Clean policy source.",
    }

    assert ContextualRAG._citation_excerpt(payload) == "Clean policy source."


def test_citation_excerpt_supports_existing_index_payloads() -> None:
    payload = {"document": "Existing stored source text."}

    assert ContextualRAG._citation_excerpt(payload) == "Existing stored source text."

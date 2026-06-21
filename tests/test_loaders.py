from pathlib import Path

from supportflow.loaders import load_faq_documents, load_markdown


def test_frontmatter_is_parsed(tmp_path: Path) -> None:
    path = tmp_path / "policy.md"
    path.write_text(
        "---\ndocument_id: policy-v1\ntitle: Returns\nversion: 1.0\n---\n\nPolicy body.",
        encoding="utf-8",
    )
    document = load_markdown(path)
    assert document.document_id == "policy-v1"
    assert document.metadata["version"] == "1.0"
    assert document.content == "Policy body."


def test_faq_loader_removes_synthetic_duplicates(tmp_path: Path) -> None:
    (tmp_path / "faqs.csv").write_text(
        "faq_id,category,question,answer,related_policy_id,last_updated\n"
        "FAQ-001,delivery,Where is it?,Check tracking.,delivery-v1,2026-01-01\n"
        "FAQ-002,delivery,Where is it? #20,Check tracking.,delivery-v1,2026-01-01\n",
        encoding="utf-8",
    )

    documents = load_faq_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].document_id == "faq-001"
    assert documents[0].title == "FAQ: Where is it?"
    assert "#20" not in documents[0].content

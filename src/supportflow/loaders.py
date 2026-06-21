import csv
import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from supportflow.models import KnowledgeDocument


FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
SYNTHETIC_QUESTION_SUFFIX = re.compile(r"\s+#\d+\s*$")


def load_markdown(path: Path) -> KnowledgeDocument:
    text = path.read_text(encoding="utf-8")
    metadata: dict[str, Any] = {"source": str(path)}
    match = FRONTMATTER.match(text)
    if match:
        for line in match.group(1).splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip().strip('"').strip("'")
        text = text[match.end():]
    document_id = str(metadata.get("document_id", path.stem))
    title = str(metadata.get("title", path.stem.replace("-", " ").title()))
    return KnowledgeDocument(
        document_id=document_id, title=title, content=text.strip(), metadata=metadata
    )


def load_knowledge(directory: Path) -> list[KnowledgeDocument]:
    return [load_markdown(path) for path in sorted(directory.glob("*.md"))]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_pdf(path: Path, metadata: dict[str, Any]) -> KnowledgeDocument:
    pages = [page.extract_text() or "" for page in PdfReader(path).pages]
    content = "\n\n".join(page.strip() for page in pages if page.strip())
    if not content:
        raise ValueError(f"No extractable text found in PDF: {path}")
    enriched = {**metadata, "source": str(path), "source_format": "pdf"}
    return KnowledgeDocument(
        document_id=str(metadata["policy_id"]),
        title=str(metadata["title"]),
        content=content,
        metadata=enriched,
    )


def load_policy_documents(knowledge_dir: Path) -> list[KnowledgeDocument]:
    documents = []
    for metadata in load_csv(knowledge_dir / "policy_metadata.csv"):
        if metadata.get("active", "true").casefold() != "true":
            continue
        documents.append(load_pdf(knowledge_dir / "policies" / metadata["filename"], metadata))
    return documents


def load_faq_documents(knowledge_dir: Path) -> list[KnowledgeDocument]:
    documents = []
    seen: set[tuple[str, str, str]] = set()
    for faq in load_csv(knowledge_dir / "faqs.csv"):
        question = SYNTHETIC_QUESTION_SUFFIX.sub("", faq["question"]).strip()
        answer = faq["answer"].strip()
        policy_id = faq["related_policy_id"].strip()
        deduplication_key = (policy_id.casefold(), question.casefold(), answer.casefold())
        if deduplication_key in seen:
            continue
        seen.add(deduplication_key)
        faq_id = faq["faq_id"].casefold()
        documents.append(
            KnowledgeDocument(
                document_id=faq_id,
                title=f"FAQ: {question}",
                content=f"Question: {question}\nAnswer: {answer}",
                metadata={
                    "document_type": "faq",
                    "related_policy_id": policy_id,
                    "faq_id": faq["faq_id"],
                    "category": faq.get("category", ""),
                    "last_updated": faq.get("last_updated", ""),
                },
            )
        )
    return documents


def load_knowledge_base(data_dir: Path) -> list[KnowledgeDocument]:
    knowledge_dir = data_dir / "knowledge"
    return load_policy_documents(knowledge_dir) + load_faq_documents(knowledge_dir)


def find_record(path: Path, id_field: str, record_id: str | None) -> dict[str, Any] | None:
    if not record_id:
        return None
    with path.open(encoding="utf-8") as file:
        records = json.load(file)
    return next((record for record in records if record.get(id_field) == record_id), None)


def find_csv_record(path: Path, id_field: str, record_id: str | None) -> dict[str, str] | None:
    if not record_id:
        return None
    return next((row for row in load_csv(path) if row.get(id_field) == record_id), None)


def find_csv_records(path: Path, id_field: str, record_id: str | None) -> list[dict[str, str]]:
    if not record_id:
        return []
    return [row for row in load_csv(path) if row.get(id_field) == record_id]

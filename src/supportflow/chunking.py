import re

from supportflow.models import KnowledgeDocument


def chunk_document(document: KnowledgeDocument, max_chars: int = 1200) -> list[str]:
    sections = [part.strip() for part in re.split(r"\n\s*\n", document.content) if part.strip()]
    chunks: list[str] = []
    current = ""
    for section in sections:
        candidate = f"{current}\n\n{section}".strip()
        if current and len(candidate) > max_chars:
            chunks.append(current)
            current = section
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks

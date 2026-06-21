import re


STOPWORDS = {
    "a",
    "after",
    "and",
    "are",
    "be",
    "before",
    "for",
    "from",
    "is",
    "it",
    "must",
    "of",
    "or",
    "our",
    "the",
    "their",
    "to",
    "within",
}
ABSTENTION_PATTERNS = (
    "cannot determine",
    "can't determine",
    "do not have enough",
    "don't have enough",
    "insufficient information",
    "unable to provide",
    "unable to find",
    "need more information",
    "provide more information",
    "require more information",
    "not provided",
    "not covered",
    "outside the available",
    "outside our support",
    "could you provide",
    "please provide",
)


def _tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.casefold())) - STOPWORDS
    return {token[:-1] if len(token) > 4 and token.endswith("s") else token for token in tokens}


def concept_coverage(answer: str, required_facts: list[str]) -> float:
    if not required_facts:
        return 1.0
    answer_tokens = _tokens(answer)
    scores = []
    for fact in required_facts:
        fact_tokens = _tokens(fact)
        scores.append(len(answer_tokens & fact_tokens) / len(fact_tokens) if fact_tokens else 1.0)
    return sum(scores) / len(scores)


def retrieval_rank(document_ids: list[str], expected_document_id: str | None) -> int | None:
    if not expected_document_id:
        return None
    try:
        return document_ids.index(expected_document_id) + 1
    except ValueError:
        return 0


def response_abstained(answer: str) -> bool:
    normalized = " ".join(answer.casefold().split())
    return any(pattern in normalized for pattern in ABSTENTION_PATTERNS)

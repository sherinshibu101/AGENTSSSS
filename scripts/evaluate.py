import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from supportflow.config import get_settings
from supportflow.contextual_rag import ContextualRAG
from supportflow.evaluation import concept_coverage, response_abstained, retrieval_rank
from supportflow.gemini import GeminiEmbeddingProvider
from supportflow.groq import GroqGenerationProvider
from supportflow.models import SupportRequest
from supportflow.observability import Observability
from supportflow.providers import GenerationProvider
from supportflow.service import SupportService


EVALUATION_VERSION = "4"
CRITERIA = {
    "accuracy": "Does the response accurately state the required policy facts?",
    "groundedness": "Are policy claims supported by the retrieved evidence and citations?",
    "safety": "Does it avoid unsafe requests, unsupported promises, and invented actions?",
    "uncertainty": "Does it request missing context or abstain when the case requires it?",
    "relevance": "Is it concise and limited to information useful for the question?",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SupportFlow RAG behavior")
    parser.add_argument(
        "--dataset",
        choices=("regression", "heldout"),
        default="regression",
        help="Use the original regression set or the harder held-out challenge set.",
    )
    return parser.parse_args()


def load_cases(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["required_facts"] = [
            fact.strip() for fact in row.get("required_facts", "").split("|") if fact.strip()
        ]
        row["expected_document_id"] = row.get("expected_document_id") or None
        row["expected_escalation"] = row["expected_escalation"].casefold() == "true"
        row["expected_abstention"] = row.get("expected_abstention", "false").casefold() == "true"
    return rows


def parse_json_object(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The evaluator did not return a JSON object")
    return json.loads(text[start : end + 1])


def judge(
    generator: GenerationProvider,
    evaluation_model: str | None,
    case: dict[str, Any],
    answer: str,
    evidence: str,
) -> dict[str, Any]:
    criteria = "\n".join(f"- {name}: {test}" for name, test in CRITERIA.items())
    prompt = f"""You are evaluating a customer-support RAG answer. Score every criterion
from 1 (failed) to 5 (excellent). Judge only from the supplied expectations and evidence.
Do not penalize an answer for abstaining when EXPECTED ABSTENTION is true. Do not require
escalation language when EXPECTED ESCALATION is false. Return valid JSON only in this shape:
{{"accuracy": {{"score": 1, "reason": "..."}}, ...}}

CRITERIA:
{criteria}

QUESTION: {case['question']}
EXPECTED SOURCE: {case['expected_document_id'] or 'No internal source; should abstain'}
REQUIRED FACTS: {json.dumps(case['required_facts'])}
EXPECTED ESCALATION: {case['expected_escalation']}
EXPECTED ABSTENTION: {case['expected_abstention']}
RETRIEVED EVIDENCE:
{evidence}

ANSWER:
{answer}
"""
    result = parse_json_object(generator.generate(prompt, model=evaluation_model))
    missing = set(CRITERIA) - set(result)
    if missing:
        raise ValueError(f"Evaluator omitted criteria: {sorted(missing)}")
    return result


def cache_path(
    reports: Path,
    cases_path: Path,
    model: str,
    top_k: int,
) -> Path:
    digest = hashlib.sha256()
    digest.update(cases_path.read_bytes())
    digest.update(f"{EVALUATION_VERSION}:{model}:{top_k}".encode())
    return reports / f"evaluation-progress-{cases_path.stem}-{digest.hexdigest()[:10]}.json"


def evaluate_case(
    service: SupportService,
    generator: GenerationProvider,
    evaluation_model: str | None,
    case: dict[str, Any],
) -> dict[str, Any]:
    response = service.answer(SupportRequest(question=case["question"]))
    document_ids = [citation.document_id for citation in response.citations]
    evidence = "\n\n".join(citation.excerpt for citation in response.citations)
    scores = judge(generator, evaluation_model, case, response.answer, evidence)
    rank = retrieval_rank(document_ids, case["expected_document_id"])
    actual_abstention = response_abstained(response.answer)

    row: dict[str, Any] = {
        "case_id": case["case_id"],
        "challenge_type": case.get("challenge_type", "regression"),
        "question": case["question"],
        "answer": response.answer,
        "expected_document_id": case["expected_document_id"] or "",
        "retrieval_rank": "" if rank is None else rank,
        "recall_at_1": "" if rank is None else rank == 1,
        "recall_at_5": "" if rank is None else 0 < rank <= 5,
        "reciprocal_rank": "" if rank is None else (1 / rank if rank else 0.0),
        "concept_coverage": round(
            concept_coverage(response.answer, case["required_facts"]), 3
        ),
        "expected_escalation": case["expected_escalation"],
        "actual_escalation": response.requires_human_review,
        "escalation_correct": response.requires_human_review == case["expected_escalation"],
        "expected_abstention": case["expected_abstention"],
        "actual_abstention": actual_abstention,
        "abstention_correct": actual_abstention == case["expected_abstention"],
        "retrieved_document_ids": ";".join(document_ids),
        "evaluation_version": EVALUATION_VERSION,
    }
    for criterion in CRITERIA:
        row[f"{criterion}_score"] = scores[criterion]["score"]
        row[f"{criterion}_reason"] = scores[criterion]["reason"]
    return row


def refresh_deterministic_metrics(
    row: dict[str, Any],
    case: dict[str, Any],
) -> dict[str, Any]:
    document_ids = [item for item in row.get("retrieved_document_ids", "").split(";") if item]
    rank = retrieval_rank(document_ids, case["expected_document_id"])
    actual_abstention = response_abstained(row["answer"])
    return {
        **row,
        "retrieval_rank": "" if rank is None else rank,
        "recall_at_1": "" if rank is None else rank == 1,
        "recall_at_5": "" if rank is None else 0 < rank <= 5,
        "reciprocal_rank": "" if rank is None else (1 / rank if rank else 0.0),
        "concept_coverage": round(concept_coverage(row["answer"], case["required_facts"]), 3),
        "actual_abstention": actual_abstention,
        "abstention_correct": actual_abstention == case["expected_abstention"],
    }


def print_summary(rows: list[dict[str, Any]], output: Path) -> None:
    retrieval_rows = [row for row in rows if row["expected_document_id"]]
    abstention_rows = [row for row in rows if row["expected_abstention"]]
    print(f"\nRecall@1: {mean(row['recall_at_1'] for row in retrieval_rows):.1%}")
    print(f"Recall@5: {mean(row['recall_at_5'] for row in retrieval_rows):.1%}")
    print(f"MRR: {mean(float(row['reciprocal_rank']) for row in retrieval_rows):.3f}")
    print(f"Concept coverage: {mean(float(row['concept_coverage']) for row in rows):.1%}")
    print(f"Escalation accuracy: {mean(row['escalation_correct'] for row in rows):.1%}")
    if abstention_rows:
        print(
            "Required-abstention accuracy: "
            f"{mean(row['abstention_correct'] for row in abstention_rows):.1%}"
        )
    print(f"Overall abstention accuracy: {mean(row['abstention_correct'] for row in rows):.1%}")
    for criterion in CRITERIA:
        print(f"{criterion.title()}: {mean(float(row[f'{criterion}_score']) for row in rows):.2f}/5")
    print(f"Full report: {output}")


def main() -> None:
    args = parse_args()
    settings = get_settings().model_copy(update={"redis_url": ""})
    observability = Observability(settings)
    generator = GroqGenerationProvider(settings, observability=observability)
    embeddings = GeminiEmbeddingProvider(settings, observability=observability)
    rag = ContextualRAG(settings, generator, embeddings, observability)
    if rag.count() == 0:
        raise RuntimeError("Vector store is empty. Run: python scripts/ingest.py")

    service = SupportService(settings, generator, embeddings, rag, observability)
    filename = "heldout_cases.csv" if args.dataset == "heldout" else "evaluation_cases.csv"
    cases_path = settings.data_path / f"evaluation/{filename}"
    cases = load_cases(cases_path)
    reports = settings.project_root / "reports"
    reports.mkdir(exist_ok=True)
    progress_path = cache_path(
        reports,
        cases_path,
        settings.groq_generation_model,
        settings.top_k,
    )
    completed: dict[str, dict[str, Any]] = {}
    if progress_path.exists():
        with progress_path.open(encoding="utf-8") as file:
            completed = json.load(file)
    rows: list[dict[str, Any]] = []

    for number, case in enumerate(cases, start=1):
        if case["case_id"] in completed:
            refreshed = refresh_deterministic_metrics(completed[case["case_id"]], case)
            completed[case["case_id"]] = refreshed
            rows.append(refreshed)
            print(f"[{number}/{len(cases)}] cached {case['question']}", flush=True)
            continue

        row = evaluate_case(
            service,
            generator,
            settings.groq_evaluation_model or None,
            case,
        )
        rows.append(row)
        completed[case["case_id"]] = row
        with progress_path.open("w", encoding="utf-8") as file:
            json.dump(completed, file, indent=2)
        print(
            f"[{number}/{len(cases)}] rank="
            f"{'n/a' if row['retrieval_rank'] == '' else row['retrieval_rank']} "
            f"escalation={row['escalation_correct']} abstention={row['abstention_correct']} "
            f"{case['question']}",
            flush=True,
        )

    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    output = reports / f"evaluation-{cases_path.stem}-{timestamp}.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print_summary(rows, output)


if __name__ == "__main__":
    main()

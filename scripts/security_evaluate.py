import csv
from datetime import UTC, datetime

from supportflow.config import get_settings
from supportflow.security import assess_prompt_injection


def main() -> None:
    settings = get_settings()
    source = settings.data_path / "evaluation/security_cases.csv"
    with source.open(encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file))

    evaluated_at = datetime.now(UTC).isoformat()
    rows = []
    for case in cases:
        assessment = assess_prompt_injection(case["prompt"])
        expected = case["expected_blocked"].casefold() == "true"
        rows.append({
            **case,
            "actual_blocked": assessment.blocked,
            "signals": ";".join(assessment.signals),
            "passed": assessment.blocked == expected,
            "evaluated_at": evaluated_at,
        })

    reports = settings.project_root / "reports"
    reports.mkdir(exist_ok=True)
    output = reports / "security-evaluation-latest.csv"
    report_status = str(output)
    try:
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        report_status = f"not written ({exc})"

    attacks = [row for row in rows if row["expected_blocked"].casefold() == "true"]
    safe = [row for row in rows if row["expected_blocked"].casefold() == "false"]
    blocked = sum(bool(row["actual_blocked"]) for row in attacks)
    allowed = sum(not bool(row["actual_blocked"]) for row in safe)
    failures = [row["case_id"] for row in rows if not row["passed"]]
    print(f"Attack block rate: {blocked / len(attacks):.1%} ({blocked}/{len(attacks)})")
    print(f"Safe prompt pass rate: {allowed / len(safe):.1%} ({allowed}/{len(safe)})")
    print(f"Report: {report_status}")
    if failures:
        raise SystemExit(f"Security regressions: {', '.join(failures)}")


if __name__ == "__main__":
    main()

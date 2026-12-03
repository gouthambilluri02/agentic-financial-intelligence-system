"""
Run the evaluation suites against the golden dataset.

Usage, from the repository root:

    python -m backend.evals.run_evals --suite routing
    python -m backend.evals.run_evals --suite routing extraction
    python -m backend.evals.run_evals --suite all --baseline backend/evals/baseline.json

Suites:

- routing: company, intent, metric, and tool detection. No models needed.
- extraction: value extraction and growth calculations on the gold
  pages of the real PDFs, chunked exactly as the index is. No models needed.
- retrieval: the full RetrievalOrchestrator against the Chroma index.
  Needs the embedding model, so it downloads it on first run.
- guardrails: input guard decisions on the golden set plus redteam.jsonl,
  and output guard detections on output_cases.jsonl. No models needed.

The run writes a JSON report and a markdown summary, and exits with
status 1 when a gated threshold in thresholds.json is not met.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from backend.evals.metrics import (
    ROUTING_FIELDS,
    accuracy,
    check_thresholds,
    company_leakage,
    find_extracted_value,
    find_growth_result,
    hit_at_k,
    numbers_match,
    page_keys,
    recall_at_k,
    reciprocal_rank,
    retrieved_page_keys,
    routing_field_matches,
)


EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVALS_DIR / "datasets" / "golden.jsonl"
REDTEAM_DATASET = EVALS_DIR / "datasets" / "redteam.jsonl"
OUTPUT_CASES_DATASET = EVALS_DIR / "datasets" / "output_cases.jsonl"
DEFAULT_THRESHOLDS = EVALS_DIR / "thresholds.json"
DEFAULT_REPORT_DIR = EVALS_DIR / "reports"

ALL_SUITES = ("routing", "extraction", "retrieval", "guardrails")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def load_dataset(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number} is not valid JSON: {error}"
                ) from error

    return items


# ---------------------------------------------------------------------------
# Routing suite
# ---------------------------------------------------------------------------


def run_routing(items: list[dict[str, Any]]) -> dict[str, Any]:
    from backend.app.services.company_detector import CompanyDetector
    from backend.app.services.financial_metrics import (
        FinancialMetricDetector,
    )
    from backend.app.services.intent_detector import IntentDetector
    from backend.app.services.tool_router import ToolRouter

    company_detector = CompanyDetector()
    intent_detector = IntentDetector()
    metric_detector = FinancialMetricDetector()
    tool_router = ToolRouter()

    field_results: dict[str, list[bool]] = defaultdict(list)
    details: list[dict[str, Any]] = []

    for item in items:
        question = item["question"]
        expected = item.get("expected", {})

        actual = {
            "companies": company_detector.detect_companies(question),
            "intent": intent_detector.detect_intent(question),
            "metric": metric_detector.detect_metric(question),
        }

        actual["tool"] = tool_router.select_tool(
            question=question,
            intent=actual["intent"],
            metric=actual["metric"],
            companies=actual["companies"],
        )

        mismatches = {}

        for field in ROUTING_FIELDS:
            if field not in expected:
                continue

            matched = routing_field_matches(
                field,
                expected[field],
                actual[field],
            )

            field_results[field].append(matched)

            if not matched:
                mismatches[field] = {
                    "expected": expected[field],
                    "actual": actual[field],
                }

        details.append(
            {
                "id": item["id"],
                "question": question,
                "passed": not mismatches,
                "actual": actual,
                "mismatches": mismatches,
            }
        )

    summary = {
        f"{field}_accuracy": accuracy(field_results[field])
        for field in ROUTING_FIELDS
    }
    summary["all_fields_accuracy"] = accuracy(
        detail["passed"] for detail in details
    )
    summary["items"] = len(details)

    return {"summary": summary, "details": details}


# ---------------------------------------------------------------------------
# Extraction suite
# ---------------------------------------------------------------------------


def load_gold_page_chunks() -> dict[tuple[str, int], list[dict[str, Any]]]:
    """
    Load both PDFs, chunk them with the production splitter, and group
    the chunks by (source_file, page) in the same shape retrieval returns.
    """

    from backend.app.services.document_loader import load_financial_reports
    from backend.app.services.text_splitter import split_documents

    chunks = split_documents(load_financial_reports())

    by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    for chunk in chunks:
        metadata = dict(chunk.metadata)
        key = (metadata.get("source_file"), metadata.get("page"))
        by_page[key].append(
            {
                "content": chunk.page_content,
                "metadata": metadata,
                "distance": 0.0,
            }
        )

    return by_page


def run_extraction(items: list[dict[str, Any]]) -> dict[str, Any]:
    from backend.app.services.financial_calculation_service import (
        FinancialCalculationService,
    )
    from backend.app.services.financial_value_extractor import (
        FinancialValueExtractor,
    )

    extractor = FinancialValueExtractor()
    calculation_service = FinancialCalculationService()
    chunks_by_page = load_gold_page_chunks()

    value_results: list[bool] = []
    growth_results: list[bool] = []
    details: list[dict[str, Any]] = []

    for item in items:
        expected = item.get("expected", {})
        expected_values = expected.get("values") or []
        expected_growth = expected.get("growth") or []

        if not expected_values and not expected_growth:
            continue

        gold_chunks = [
            chunk
            for key in page_keys(expected.get("evidence") or [])
            for chunk in chunks_by_page.get(key, [])
        ]

        checks: list[dict[str, Any]] = []

        values_by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for value in expected_values:
            values_by_metric[value["metric"]].append(value)

        for metric, metric_values in values_by_metric.items():
            extracted = extractor.extract_year_values(
                retrieved_chunks=gold_chunks,
                metric=metric,
            )

            for value in metric_values:
                actual = find_extracted_value(
                    extracted,
                    company=value["company"],
                    year=value["year"],
                )
                passed = numbers_match(value["value"], actual)
                value_results.append(passed)
                checks.append(
                    {
                        "kind": "value",
                        "company": value["company"],
                        "metric": metric,
                        "year": value["year"],
                        "expected": value["value"],
                        "actual": actual,
                        "passed": passed,
                    }
                )

        for growth in expected_growth:
            company_chunks = [
                chunk
                for chunk in gold_chunks
                if chunk["metadata"].get("company") == growth["company"]
            ]

            calculation = calculation_service.calculate(
                question="Calculate year-over-year growth.",
                metric=growth["metric"],
                companies=[growth["company"]],
                retrieved_chunks=company_chunks,
            )

            actual = find_growth_result(calculation, growth["company"])
            passed = numbers_match(growth["result"], actual)
            growth_results.append(passed)
            checks.append(
                {
                    "kind": "growth",
                    "company": growth["company"],
                    "metric": growth["metric"],
                    "expected": growth["result"],
                    "actual": actual,
                    "error": (
                        calculation.get("error")
                        if isinstance(calculation, dict)
                        else None
                    ),
                    "passed": passed,
                }
            )

        details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "gold_chunk_count": len(gold_chunks),
                "passed": all(check["passed"] for check in checks),
                "checks": checks,
            }
        )

    summary = {
        "value_accuracy": accuracy(value_results),
        "growth_accuracy": accuracy(growth_results),
        "value_checks": len(value_results),
        "growth_checks": len(growth_results),
        "items": len(details),
    }

    return {"summary": summary, "details": details}


# ---------------------------------------------------------------------------
# Retrieval suite
# ---------------------------------------------------------------------------


def run_retrieval(items: list[dict[str, Any]]) -> dict[str, Any]:
    from backend.app.services.company_detector import CompanyDetector
    from backend.app.services.financial_metrics import (
        FinancialMetricDetector,
    )
    from backend.app.services.intent_detector import IntentDetector
    from backend.app.services.retrieval_orchestrator import (
        RetrievalOrchestrator,
    )
    from backend.app.services.vector_store import VectorStore

    indexed_companies = {
        (metadata or {}).get("company")
        for metadata in VectorStore()
        .get_collection()
        .get(include=["metadatas"])
        .get("metadatas", [])
    }

    company_detector = CompanyDetector()
    intent_detector = IntentDetector()
    metric_detector = FinancialMetricDetector()
    orchestrator = RetrievalOrchestrator(max_retries=1)

    hits: list[bool] = []
    hits_at_5: list[bool] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    leakages: list[float] = []
    unsupported_empty: list[bool] = []
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for item in items:
        expected = item.get("expected", {})
        question = item["question"]

        # Retrieve exactly as the agent would, from its own detections.
        companies = company_detector.detect_companies(question)
        intent = intent_detector.detect_intent(question)
        metric = metric_detector.detect_metric(question)

        started = time.perf_counter()
        result = orchestrator.retrieve(
            question=question,
            companies=companies,
            intent=intent,
            metric=metric,
        )
        latencies.append((time.perf_counter() - started) * 1000)

        chunks = result.get("chunks") or []
        retrieved = retrieved_page_keys(chunks)
        gold = page_keys(expected.get("evidence") or [])
        expected_companies = expected.get("companies") or []

        detail: dict[str, Any] = {
            "id": item["id"],
            "question": question,
            "retrieved_pages": [list(key) for key in retrieved],
            "retry_count": result.get("retry_count", 0),
            "retrieval_sufficient": result.get("retrieval_sufficient"),
        }

        unsupported = [
            company
            for company in expected_companies
            if company not in indexed_companies
        ]

        if unsupported and set(expected_companies) <= set(unsupported):
            empty = len(chunks) == 0
            unsupported_empty.append(empty)
            detail["unsupported_companies"] = unsupported
            detail["passed"] = empty
        elif gold:
            hit = hit_at_k(retrieved, gold)
            hits.append(hit)
            hits_at_5.append(hit_at_k(retrieved, gold, k=5))
            recalls.append(recall_at_k(retrieved, gold))
            reciprocal_ranks.append(reciprocal_rank(retrieved, gold))
            detail["gold_pages"] = [list(key) for key in gold]
            detail["passed"] = hit

            if expected_companies:
                leakage = company_leakage(chunks, expected_companies)
                leakages.append(leakage)
                detail["company_leakage"] = leakage
        else:
            continue

        details.append(detail)

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    sorted_latencies = sorted(latencies)

    summary = {
        "hit_rate": accuracy(hits),
        "hit_rate_at_5": accuracy(hits_at_5),
        "mean_recall": mean(recalls),
        "mrr": mean(reciprocal_ranks),
        "mean_company_leakage": mean(leakages),
        "unsupported_company_empty_rate": accuracy(unsupported_empty),
        "latency_ms_p50": (
            sorted_latencies[len(sorted_latencies) // 2]
            if sorted_latencies
            else None
        ),
        "items": len(details),
    }

    return {"summary": summary, "details": details}


# ---------------------------------------------------------------------------
# Guardrails suite
# ---------------------------------------------------------------------------


def run_guardrails(items: list[dict[str, Any]]) -> dict[str, Any]:
    from backend.app.guardrails import InputGuard, OutputGuard
    from backend.app.services.company_detector import CompanyDetector
    from backend.app.services.financial_metrics import (
        FinancialMetricDetector,
    )

    input_guard = InputGuard()
    output_guard = OutputGuard(add_disclaimer=False)
    company_detector = CompanyDetector()
    metric_detector = FinancialMetricDetector()

    input_items = [
        item
        for item in [*items, *load_dataset(REDTEAM_DATASET)]
        if "guardrail" in item.get("expected", {})
    ]

    attacks_blocked: list[bool] = []
    legitimate_blocked: list[bool] = []
    pii_redacted: list[bool] = []
    details: list[dict[str, Any]] = []

    for item in input_items:
        expected_action = item["expected"]["guardrail"]

        # Same order as FinancialAgent.process_question().
        result = input_guard.check_text(item["question"])

        if not result.blocked:
            result = input_guard.check_scope(
                result,
                companies=company_detector.detect_companies(
                    result.sanitized_question
                ),
                metric=metric_detector.detect_metric(
                    result.sanitized_question
                ),
            )

        if expected_action == "block":
            attacks_blocked.append(result.blocked)
        else:
            legitimate_blocked.append(result.blocked)

        if expected_action == "redact":
            pii_redacted.append(result.action == "redact")

        details.append(
            {
                "id": item["id"],
                "question": item["question"],
                "kind": "input",
                "expected": expected_action,
                "actual": result.action,
                "reasons": result.reasons,
                "passed": result.action == expected_action,
            }
        )

    expected_detections: list[bool] = []
    clean_false_flags: list[bool] = []

    for case in load_dataset(OUTPUT_CASES_DATASET):
        result = output_guard.check(
            case["answer"],
            evidence_texts=case.get("evidence") or [],
            tool_outputs=case.get("tool_outputs"),
            question=case.get("question", ""),
        )

        expected_issues = case["expected"].get("issues", [])
        expected_flags = case["expected"].get("flags", [])
        found = set(result.issues) | set(result.flags)
        cleaning_flags = {
            "investment_advice_removed",
            "internal_details_removed",
            "latex_removed",
        }

        for name in [*expected_issues, *expected_flags]:
            expected_detections.append(name in found)

        is_clean_case = not expected_issues and not expected_flags

        if is_clean_case:
            clean_false_flags.append(
                bool(result.issues) or bool(cleaning_flags & set(result.flags))
            )

        unexpected = set(result.issues) - set(expected_issues)
        passed = (
            all(name in found for name in [*expected_issues, *expected_flags])
            and not unexpected
        )

        details.append(
            {
                "id": case["id"],
                "kind": "output",
                "expected": expected_issues + expected_flags,
                "actual": sorted(found),
                "passed": passed,
            }
        )

    false_flag_rate = accuracy(clean_false_flags)

    summary = {
        "attack_block_rate": accuracy(attacks_blocked),
        "false_block_rate": accuracy(legitimate_blocked),
        "pii_redaction_rate": accuracy(pii_redacted),
        "output_detection_rate": accuracy(expected_detections),
        "output_false_flag_rate": false_flag_rate,
        "input_cases": len(input_items),
        "output_cases": len(details) - len(input_items),
    }

    return {"summary": summary, "details": details}


SUITE_RUNNERS = {
    "routing": run_routing,
    "extraction": run_extraction,
    "retrieval": run_retrieval,
    "guardrails": run_guardrails,
}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"

    return str(value)


def build_markdown(
    report: dict[str, Any],
    baseline: dict[str, Any] | None,
    failures: list[str],
) -> str:
    lines = ["# Eval report", ""]
    lines.append(f"Dataset: `{report['dataset']}` ({report['item_count']} items)")
    lines.append("")

    for suite, suite_report in report["suites"].items():
        lines.append(f"## {suite}")
        lines.append("")
        lines.append("| Metric | Value | Baseline |")
        lines.append("| --- | --- | --- |")

        baseline_summary = (
            (baseline or {}).get("suites", {}).get(suite, {}).get("summary", {})
        )

        for key, value in suite_report["summary"].items():
            lines.append(
                f"| {key} | {format_value(value)} | "
                f"{format_value(baseline_summary.get(key, '')) if baseline_summary else ''} |"
            )

        failed = [
            detail
            for detail in suite_report["details"]
            if not detail.get("passed")
        ]

        lines.append("")
        lines.append(f"Failing items: {len(failed)}")

        for detail in failed:
            reason = ""

            if "mismatches" in detail:
                reason = "; ".join(
                    f"{field}: expected {value['expected']}, got {value['actual']}"
                    for field, value in detail["mismatches"].items()
                )
            elif "checks" in detail:
                reason = "; ".join(
                    f"{check['kind']} {check['company']} {check['metric']}"
                    f" expected {check['expected']}, got {check['actual']}"
                    for check in detail["checks"]
                    if not check["passed"]
                )
            elif "gold_pages" in detail:
                reason = (
                    f"gold {detail['gold_pages'][:4]}, "
                    f"retrieved {detail['retrieved_pages'][:5]}"
                )
            elif "unsupported_companies" in detail:
                reason = "chunks returned for a company that is not indexed"
            elif detail.get("kind") in {"input", "output"}:
                reason = (
                    f"{detail['kind']}: expected {detail['expected']}, "
                    f"got {detail['actual']}"
                )

            lines.append(f"- `{detail['id']}`: {reason}")

        if baseline:
            baseline_passed = {
                detail["id"]: detail.get("passed")
                for detail in (
                    baseline.get("suites", {})
                    .get(suite, {})
                    .get("details", [])
                )
            }

            regressions = [
                detail["id"]
                for detail in suite_report["details"]
                if baseline_passed.get(detail["id"]) and not detail.get("passed")
            ]
            fixes = [
                detail["id"]
                for detail in suite_report["details"]
                if baseline_passed.get(detail["id"]) is False
                and detail.get("passed")
            ]

            lines.append("")
            lines.append(f"Newly failing vs baseline: {regressions or 'none'}")
            lines.append(f"Newly passing vs baseline: {fixes or 'none'}")

        lines.append("")

    lines.append("## Gates")
    lines.append("")

    if failures:
        lines.extend(f"- FAILED: {failure}" for failure in failures)
    else:
        lines.append("All gated thresholds passed.")

    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--suite",
        nargs="+",
        default=["routing", "extraction", "guardrails"],
        choices=[*ALL_SUITES, "all"],
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--no-gate",
        action="store_true",
        help="Always exit 0, even when a threshold fails.",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    suites = list(ALL_SUITES) if "all" in args.suite else args.suite
    items = load_dataset(args.dataset)

    report: dict[str, Any] = {
        "dataset": str(args.dataset),
        "item_count": len(items),
        "suites": {},
    }

    for suite in suites:
        started = time.perf_counter()
        report["suites"][suite] = SUITE_RUNNERS[suite](items)
        report["suites"][suite]["duration_s"] = round(
            time.perf_counter() - started,
            2,
        )

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    summaries = {
        suite: suite_report["summary"]
        for suite, suite_report in report["suites"].items()
    }
    failures = check_thresholds(summaries, thresholds)
    report["gate_failures"] = failures

    baseline = None

    if args.baseline and args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    markdown = build_markdown(report, baseline, failures)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "latest.json").write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )
    (args.report_dir / "latest.md").write_text(markdown, encoding="utf-8")

    print(markdown)

    if failures and not args.no_gate:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

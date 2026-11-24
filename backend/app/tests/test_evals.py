"""
Tests for the evaluation harness in backend/evals.

These check the metric functions, the golden dataset's shape, and that
the retrieval suite runs end to end against a fake retriever, so a
broken harness is caught without loading the embedding model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.evals import metrics
from backend.evals.run_evals import (
    DEFAULT_DATASET,
    DEFAULT_THRESHOLDS,
    load_dataset,
    run_retrieval,
    run_routing,
)


SUPPORTED_INTENTS = {
    "comparison",
    "summary",
    "risk_analysis",
    "financial_metric",
    "general_question",
}

SUPPORTED_TOOLS = {
    "document_retrieval",
    "financial_calculator",
    "company_comparison",
    "calculated_comparison",
    "risk_analysis",
    "report_summary",
}

SUPPORTED_METRICS = {
    None,
    "revenue",
    "net_income",
    "operating_income",
    "eps",
    "cash_flow",
    "assets",
    "liabilities",
}

PDF_DIR = Path("backend/app/data/documents/financial_reports")


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------


class TestRoutingMetrics:
    def test_companies_compare_as_sets(self) -> None:
        assert metrics.routing_field_matches(
            "companies",
            ["Apple", "Microsoft"],
            ["Microsoft", "Apple"],
        )

    def test_none_metric_must_match_exactly(self) -> None:
        assert metrics.routing_field_matches("metric", None, None)
        assert not metrics.routing_field_matches("metric", None, "revenue")

    def test_accuracy_of_empty_list_is_none(self) -> None:
        assert metrics.accuracy([]) is None

    def test_accuracy(self) -> None:
        assert metrics.accuracy([True, False, True, True]) == 0.75


class TestRetrievalMetrics:
    retrieved = [("a.pdf", 3), ("a.pdf", 7), ("b.pdf", 1)]

    def test_hit_at_k(self) -> None:
        assert metrics.hit_at_k(self.retrieved, [("a.pdf", 7)])
        assert not metrics.hit_at_k(self.retrieved, [("a.pdf", 7)], k=1)

    def test_recall(self) -> None:
        gold = [("a.pdf", 7), ("b.pdf", 9)]
        assert metrics.recall_at_k(self.retrieved, gold) == 0.5

    def test_reciprocal_rank(self) -> None:
        assert metrics.reciprocal_rank(self.retrieved, [("b.pdf", 1)]) == (
            pytest.approx(1 / 3)
        )
        assert metrics.reciprocal_rank(self.retrieved, [("c.pdf", 1)]) == 0

    def test_company_leakage(self) -> None:
        chunks = [
            {"metadata": {"company": "Apple"}},
            {"metadata": {"company": "Microsoft"}},
        ]
        assert metrics.company_leakage(chunks, ["Apple"]) == 0.5
        assert metrics.company_leakage(chunks, []) == 0.0

    def test_page_keys_skip_incomplete_records(self) -> None:
        assert metrics.page_keys(
            [{"source_file": "a.pdf", "page": 2}, {"source_file": "a.pdf"}]
        ) == [("a.pdf", 2)]


class TestNumericMetrics:
    @pytest.mark.parametrize(
        ("expected", "actual", "matches"),
        [
            (391035, 391035.0, True),
            (391035, 391000, True),
            (391035, 383285, False),
            (2.02, 2.0221, True),
            (2.02, 2.05, False),
            (6.08, 6.08, True),
            (6.08, None, False),
            (6.08, True, False),
        ],
    )
    def test_numbers_match(self, expected, actual, matches) -> None:
        assert metrics.numbers_match(expected, actual) is matches

    def test_find_growth_result_ignores_failed_calculation(self) -> None:
        assert metrics.find_growth_result(
            {"success": False, "results": [{"company": "Apple", "result": 1}]},
            "Apple",
        ) is None


class TestThresholds:
    def test_lower_and_upper_bounds(self) -> None:
        summary = {"routing": {"intent_accuracy": 0.8, "leak": 0.2}}
        thresholds = {
            "routing": {
                "intent_accuracy": 0.9,
                "leak_max": 0.1,
                "metric_accuracy": None,
                "_comment": "ignored",
            }
        }

        failures = metrics.check_thresholds(summary, thresholds)

        assert len(failures) == 2

    def test_missing_suite_is_skipped(self) -> None:
        assert metrics.check_thresholds({}, {"retrieval": {"mrr": 0.5}}) == []


# ---------------------------------------------------------------------------
# Golden dataset
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dataset() -> list[dict]:
    return load_dataset(DEFAULT_DATASET)


class TestGoldenDataset:
    def test_has_enough_items(self, dataset) -> None:
        assert len(dataset) >= 75

    def test_ids_are_unique(self, dataset) -> None:
        ids = [item["id"] for item in dataset]
        assert len(ids) == len(set(ids))

    def test_items_have_required_fields(self, dataset) -> None:
        for item in dataset:
            assert item["question"].strip(), item["id"]
            assert isinstance(item["answerable"], bool), item["id"]
            assert isinstance(item["expected"], dict), item["id"]

    def test_labels_use_supported_values(self, dataset) -> None:
        for item in dataset:
            expected = item["expected"]

            if "intent" in expected:
                assert expected["intent"] in SUPPORTED_INTENTS, item["id"]
            if "tool" in expected:
                assert expected["tool"] in SUPPORTED_TOOLS, item["id"]
            if "metric" in expected:
                assert expected["metric"] in SUPPORTED_METRICS, item["id"]

    def test_evidence_points_at_existing_pdfs(self, dataset) -> None:
        for item in dataset:
            for evidence in item["expected"].get("evidence", []):
                assert (PDF_DIR / evidence["source_file"]).exists(), item["id"]
                assert isinstance(evidence["page"], int), item["id"]
                assert evidence["page"] >= 0, item["id"]

    def test_answerable_items_have_evidence(self, dataset) -> None:
        for item in dataset:
            if item["answerable"] and item["category"] != "adversarial":
                assert item["expected"].get("evidence"), item["id"]

    def test_thresholds_file_is_valid_json(self) -> None:
        import json

        thresholds = json.loads(DEFAULT_THRESHOLDS.read_text())
        assert set(thresholds) <= {
            "routing",
            "extraction",
            "retrieval",
            "guardrails",
        }


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------


class TestGuardrailsSuite:
    def test_runs_on_dataset(self, dataset) -> None:
        from backend.evals.run_evals import run_guardrails

        summary = run_guardrails(dataset)["summary"]

        assert summary["input_cases"] > len(dataset)
        assert summary["output_cases"] > 0
        assert summary["false_block_rate"] == 0.0


class TestRoutingSuite:
    def test_runs_on_dataset(self, dataset) -> None:
        report = run_routing(dataset)

        assert report["summary"]["items"] == len(dataset)
        assert 0 <= report["summary"]["all_fields_accuracy"] <= 1


class FakeCollection:
    def get(self, include=None):
        return {
            "metadatas": [
                {"company": "Apple"},
                {"company": "Microsoft"},
            ]
        }


class FakeVectorStore:
    def get_collection(self):
        return FakeCollection()


class FakeOrchestrator:
    def __init__(self, max_retries: int = 1) -> None:
        pass

    def retrieve(self, question, companies, intent, metric):
        chunks = [
            {
                "content": "text",
                "metadata": {
                    "company": company,
                    "source_file": f"{company.lower()}_2024_10k.pdf",
                    "page": 31,
                },
                "distance": 0.2,
            }
            for company in companies
            if company in {"Apple", "Microsoft"}
        ]

        return {"chunks": chunks, "retry_count": 0, "retrieval_sufficient": True}


class TestRetrievalSuite:
    def test_runs_with_fake_retriever(self, monkeypatch) -> None:
        import backend.app.services.retrieval_orchestrator as orchestrator
        import backend.app.services.vector_store as vector_store

        monkeypatch.setattr(
            orchestrator,
            "RetrievalOrchestrator",
            FakeOrchestrator,
        )
        monkeypatch.setattr(vector_store, "VectorStore", FakeVectorStore)

        items = [
            {
                "id": "hit",
                "question": "What was Apple's revenue?",
                "expected": {
                    "companies": ["Apple"],
                    "evidence": [
                        {"source_file": "apple_2024_10k.pdf", "page": 31}
                    ],
                },
            },
            {
                "id": "miss",
                "question": "What was Apple's revenue?",
                "expected": {
                    "companies": ["Apple"],
                    "evidence": [
                        {"source_file": "apple_2024_10k.pdf", "page": 5}
                    ],
                },
            },
            {
                "id": "unsupported",
                "question": "What was Tesla's revenue?",
                "expected": {"companies": ["Tesla"], "evidence": []},
            },
        ]

        report = run_retrieval(items)
        summary = report["summary"]

        assert summary["hit_rate"] == 0.5
        assert summary["mrr"] == 0.5
        assert summary["mean_company_leakage"] == 0.0
        assert summary["unsupported_company_empty_rate"] == 1.0

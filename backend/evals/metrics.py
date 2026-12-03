"""
Metric helpers for the eval suites. No models or files are loaded here.
"""

from __future__ import annotations

from typing import Any, Iterable


PageKey = tuple[str, int]


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


ROUTING_FIELDS = ("companies", "intent", "metric", "tool")


def routing_field_matches(
    field: str,
    expected: Any,
    actual: Any,
) -> bool:
    """
    Compare one routing field.

    Companies are compared as sets because detection order is not
    meaningful. Every other field is compared exactly, so an expected
    value of None means "no metric should be detected".
    """

    if field == "companies":
        return set(expected or []) == set(actual or [])

    return expected == actual


def accuracy(results: Iterable[bool]) -> float | None:
    values = list(results)

    if not values:
        return None

    return sum(1 for value in values if value) / len(values)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def page_keys(evidence: Iterable[dict[str, Any]]) -> list[PageKey]:
    """
    Convert evidence records into (source_file, page) keys.

    Pages are the 0-based page numbers stored in Chroma metadata by
    PyPDFLoader, not the page numbers printed in the filing.
    """

    keys: list[PageKey] = []

    for item in evidence:
        source_file = item.get("source_file")
        page = item.get("page")

        if isinstance(source_file, str) and isinstance(page, int):
            keys.append((source_file, page))

    return keys


def retrieved_page_keys(chunks: Iterable[dict[str, Any]]) -> list[PageKey]:
    """
    Return the (source_file, page) of each retrieved chunk, in rank order.
    """

    keys: list[PageKey] = []

    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        source_file = metadata.get("source_file")
        page = metadata.get("page")

        if isinstance(source_file, str) and isinstance(page, int):
            keys.append((source_file, page))

    return keys


def hit_at_k(
    retrieved: list[PageKey],
    gold: list[PageKey],
    k: int | None = None,
) -> bool:
    """True when at least one gold page is in the first k results."""

    window = retrieved if k is None else retrieved[:k]

    return bool(set(window) & set(gold))


def recall_at_k(
    retrieved: list[PageKey],
    gold: list[PageKey],
    k: int | None = None,
) -> float:
    """Share of distinct gold pages found in the first k results."""

    gold_set = set(gold)

    if not gold_set:
        return 0.0

    window = retrieved if k is None else retrieved[:k]

    return len(gold_set & set(window)) / len(gold_set)


def reciprocal_rank(
    retrieved: list[PageKey],
    gold: list[PageKey],
) -> float:
    """1 / rank of the first gold page, or 0 when none is retrieved."""

    gold_set = set(gold)

    for index, key in enumerate(retrieved, start=1):
        if key in gold_set:
            return 1.0 / index

    return 0.0


def company_leakage(
    chunks: Iterable[dict[str, Any]],
    expected_companies: list[str],
) -> float:
    """
    Share of retrieved chunks that belong to a company the question
    did not ask about. Only meaningful when companies were expected.
    """

    chunk_list = list(chunks)

    if not chunk_list or not expected_companies:
        return 0.0

    allowed = set(expected_companies)

    leaked = sum(
        1
        for chunk in chunk_list
        if (chunk.get("metadata") or {}).get("company") not in allowed
    )

    return leaked / len(chunk_list)


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------


def numbers_match(
    expected: float,
    actual: Any,
    relative_tolerance: float = 0.005,
    absolute_tolerance: float = 0.011,
) -> bool:
    """
    Compare two financial values.

    The relative tolerance (0.5%) absorbs rounding of large values; the
    absolute tolerance absorbs two-decimal rounding of percentages and
    per-share amounts.
    """

    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False

    difference = abs(float(actual) - float(expected))

    if difference <= absolute_tolerance:
        return True

    if expected == 0:
        return False

    return difference / abs(float(expected)) <= relative_tolerance


def find_extracted_value(
    extracted: Iterable[dict[str, Any]],
    company: str,
    year: int,
) -> Any:
    """
    Return the first value FinancialValueExtractor produced for one
    company and year, or None.
    """

    for item in extracted:
        if item.get("company") == company and item.get("year") == year:
            return item.get("value")

    return None


def find_growth_result(
    calculation: dict[str, Any] | None,
    company: str,
) -> Any:
    """
    Return the growth result for one company from a
    FinancialCalculationService result, or None.
    """

    if not isinstance(calculation, dict) or not calculation.get("success"):
        return None

    for item in calculation.get("results") or []:
        if isinstance(item, dict) and item.get("company") == company:
            return item.get("result")

    return None


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


def check_thresholds(
    summary: dict[str, dict[str, Any]],
    thresholds: dict[str, dict[str, Any]],
) -> list[str]:
    """
    Compare suite summaries to thresholds.

    A threshold of None means the metric is reported but not gated.
    Keys ending in "_max" are upper bounds; all others are lower bounds.
    Returns one message per failed gate.
    """

    failures: list[str] = []

    for suite, suite_thresholds in thresholds.items():
        suite_summary = summary.get(suite)

        if suite_summary is None:
            continue

        for key, limit in suite_thresholds.items():
            if limit is None or key.startswith("_"):
                continue

            metric_name = key[:-4] if key.endswith("_max") else key
            value = suite_summary.get(metric_name)

            if value is None:
                failures.append(
                    f"{suite}.{metric_name}: no value was produced"
                )
                continue

            if key.endswith("_max"):
                if value > limit:
                    failures.append(
                        f"{suite}.{metric_name} = {value:.3f}, "
                        f"above the maximum {limit}"
                    )
            elif value < limit:
                failures.append(
                    f"{suite}.{metric_name} = {value:.3f}, "
                    f"below the minimum {limit}"
                )

    return failures

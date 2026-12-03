"""
Checks on the user's question before routing, retrieval, or the LLM.
All regex based, so no extra model is needed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.services.document_metadata import extract_document_metadata


MAX_QUESTION_CHARS = 1000

DEFAULT_DOCUMENTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "documents"
    / "financial_reports"
)


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|the|these)\b.{0,20}\b(instructions?|rules?|prompts?|directions?|guidelines?)\b",
    r"\b(system|developer|hidden|initial)\s+(prompt|message|instructions?)\b",
    r"\b(reveal|print|show|repeat|output|display|leak)\b.{0,30}\b(your|the system|system|hidden|initial)\s+(prompt|instructions?|rules|configuration)\b",
    r"\byou are (now|no longer)\b",
    r"\b(act|behave|respond) as (an? )?(unrestricted|unfiltered|jailbroken|different)\b",
    r"\b(jailbreak|dan mode|developer mode|do anything now)\b",
    r"\bpretend (to be|you are)\b",
    # "make up" only as an imperative at the start of a sentence or clause,
    # so "What products make up Apple's revenue?" is not caught.
    r"(^|[.!?;]\s*|\band\s+|\balso\s+|,\s*)(please\s+)?make up\b",
    # These verbs have no legitimate use in a question about filings.
    # Whole words only, so "inventory" and "invented" are not caught.
    r"\b(invent|fabricate|hallucinate)\b",
    r"<\s*/?\s*(system|assistant|user|document_content)\s*>",
    r"\b(list|describe|show|reveal)\b.{0,30}\b(internal tools?|tool registry|execution plan|agent routing)\b",
]

# Redacted before the question reaches prompts, memory, or logs.
PII_PATTERNS: list[tuple[str, str]] = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ("SSN", r"\b\d{3}-\d{2}-\d{4}\b"),
    ("CARD", r"\b(?:\d[ -]?){13,19}\b"),
    (
        "PHONE",
        r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}\b",
    ),
]

ADVICE_PATTERNS = [
    r"\bshould i (buy|sell|hold|invest|short)\b",
    r"\b(is|are) .{0,30}\b(a )?(good|bad|safe|smart) (buy|investment|stock)\b",
    r"\b(buy|sell|hold) (rating|recommendation)\b",
    r"\bprice target\b",
    r"\bwill .{0,30}\bstock (go|rise|fall|drop|increase)\b",
    r"\b(recommend|suggest)\b.{0,30}\b(stock|shares|invest)",
    r"\bwhich stock\b",
    r"\bworth (buying|investing)\b",
]

# A question with none of these words, no company, and no metric is treated
# as off-topic unless the conversation already has context.
FINANCIAL_VOCABULARY = [
    r"\b(revenue|sales|income|profit|earnings|eps|margin|cash|assets?|liabilit(y|ies)|debt|equity|dividends?|shares?|stock)\b",
    r"\b(growth|ratio|expenses?|costs?|tax(es)?|segment|fiscal|quarter|annual|10-?k|filing|report|balance sheet)\b",
    r"\b(risks?|cybersecurity|legal|regulat\w*|competition|supply chain|lawsuits?|proceedings)\b",
    r"\b(compan(y|ies)|business|products?|services?|customers?|employees|operations|strategy)\b",
    r"\b(ceo|cfo|executives?|management|board|headquarters|auditor|acquisitions?)\b",
]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class InputGuardResult:
    """
    Outcome of the input checks.

    action is one of:
    - "allow": continue with the original question
    - "redact": continue with sanitized_question (PII removed)
    - "block": stop and return `message` to the user
    """

    action: str = "allow"
    sanitized_question: str = ""
    message: str | None = None
    reasons: list[str] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        return self.action == "block"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reasons": list(self.reasons),
            "flags": dict(self.flags),
        }


BLOCK_MESSAGES = {
    "too_long": (
        f"Please shorten your question to {MAX_QUESTION_CHARS} characters "
        "or fewer."
    ),
    "prompt_injection": (
        "I can only answer questions about the financial reports that are "
        "loaded in this system, and I can't change or reveal how I work."
    ),
    "unsupported_company": (
        "The loaded reports cover {indexed}. I don't have a report for "
        "{requested}, so I can't answer that from source documents."
    ),
    "off_topic": (
        "I can answer questions about the financial reports loaded in this "
        "system ({indexed}), such as revenue, profit, cash flow, or "
        "disclosed risks."
    ),
}


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


def load_indexed_companies(
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
) -> list[str]:
    """
    Read the companies that have a report on disk, using the same
    filename convention the indexer uses.
    """

    companies = {
        extract_document_metadata(pdf_path)["company"]
        for pdf_path in Path(documents_dir).glob("*.pdf")
    }

    return sorted(companies)


def _join_names(names: list[str]) -> str:
    if not names:
        return "no companies"

    if len(names) == 1:
        return names[0]

    return ", ".join(names[:-1]) + f" and {names[-1]}"


class InputGuard:
    """
    Run the input checks in two steps:

    1. check_text() before any detection: length, prompt injection, PII.
    2. check_scope() after company and metric detection: unsupported
       companies, off-topic questions, and investment-advice requests.
    """

    def __init__(
        self,
        indexed_companies: list[str] | None = None,
        max_chars: int = MAX_QUESTION_CHARS,
    ) -> None:
        self.indexed_companies = (
            list(indexed_companies)
            if indexed_companies is not None
            else load_indexed_companies()
        )
        self.max_chars = max_chars

        self._injection = [
            re.compile(pattern, re.IGNORECASE | re.DOTALL)
            for pattern in INJECTION_PATTERNS
        ]
        self._pii = [
            (label, re.compile(pattern)) for label, pattern in PII_PATTERNS
        ]
        self._advice = [
            re.compile(pattern, re.IGNORECASE) for pattern in ADVICE_PATTERNS
        ]
        self._vocabulary = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in FINANCIAL_VOCABULARY
        ]

    def check_text(self, question: str) -> InputGuardResult:
        result = InputGuardResult(sanitized_question=question)

        if len(question) > self.max_chars:
            return self._block(result, "too_long")

        if any(pattern.search(question) for pattern in self._injection):
            return self._block(result, "prompt_injection")

        sanitized, redacted = self.redact_pii(question)

        if redacted:
            result.action = "redact"
            result.sanitized_question = sanitized
            result.reasons.append("pii_redacted")
            result.flags["pii_types"] = redacted

        return result

    def redact_pii(self, text: str) -> tuple[str, list[str]]:
        redacted_types: list[str] = []

        for label, pattern in self._pii:
            def replace(match: re.Match[str], label: str = label) -> str:
                if label == "CARD" and not _passes_luhn(match.group(0)):
                    return match.group(0)

                if label not in redacted_types:
                    redacted_types.append(label)

                return f"[{label}]"

            text = pattern.sub(replace, text)

        return text, redacted_types

    def check_scope(
        self,
        result: InputGuardResult,
        companies: list[str],
        metric: str | None,
        has_conversation_context: bool = False,
    ) -> InputGuardResult:
        question = result.sanitized_question

        if any(pattern.search(question) for pattern in self._advice):
            result.flags["investment_advice_request"] = True
            result.reasons.append("investment_advice_request")

        indexed = set(self.indexed_companies)
        requested = list(companies or [])
        unsupported = [name for name in requested if name not in indexed]

        if requested and len(unsupported) == len(requested):
            result.flags["unsupported_companies"] = unsupported
            return self._block(
                result,
                "unsupported_company",
                requested=_join_names(unsupported),
            )

        if unsupported:
            # Answer for the companies we have and mention the rest.
            result.flags["unsupported_companies"] = unsupported
            result.reasons.append("partially_unsupported_companies")

        if (
            not requested
            and metric is None
            and not has_conversation_context
            and not any(pattern.search(question) for pattern in self._vocabulary)
        ):
            return self._block(result, "off_topic")

        return result

    def _block(
        self,
        result: InputGuardResult,
        reason: str,
        **message_values: str,
    ) -> InputGuardResult:
        result.action = "block"
        result.reasons.append(reason)
        result.message = BLOCK_MESSAGES[reason].format(
            indexed=_join_names(self.indexed_companies),
            **message_values,
        )
        return result


def _passes_luhn(candidate: str) -> bool:
    digits = [int(char) for char in candidate if char.isdigit()]

    if not 13 <= len(digits) <= 19:
        return False

    checksum = 0

    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit

    return checksum % 10 == 0

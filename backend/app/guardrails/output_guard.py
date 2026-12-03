"""
Checks on every answer before it is returned.

Cleans up LaTeX, buy/sell advice and leaked internal names, and flags
numbers that don't appear in the retrieved pages or tool outputs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable


DISCLAIMER = (
    "Based only on the annual reports loaded in this system. "
    "Not investment advice."
)

# A growth or percentage result above this is almost certainly an
# extraction error (for example a "2 %" column read as a dollar value).
IMPLAUSIBLE_PERCENT = 500.0

NUMBER_PATTERN = re.compile(
    r"(?<![\w.])"
    r"(?P<neg>[-−(])?"
    r"\$?\s?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\)?"
    r"(?P<pct>\s?%)?"
    r"(?:\s*(?P<scale>trillion|billion|million|thousand|bn|mn|[BMK])\b)?",
    re.IGNORECASE,
)

SCALE_TO_MILLIONS = {
    "trillion": 1_000_000.0,
    "billion": 1_000.0,
    "bn": 1_000.0,
    "b": 1_000.0,
    "million": 1.0,
    "mn": 1.0,
    "m": 1.0,
    "thousand": 0.001,
    "k": 0.001,
}

ADVICE_SENTENCE_PATTERNS = [
    r"\b(i|we) (would )?(recommend|suggest|advise)\b.{0,60}\b(buy|sell|hold|invest|position|shares|stock)",
    r"\b(you|investors) (should|could|might want to|may want to) (consider )?(buy|sell|hold|invest|short|accumulate)",
    r"\b(strong|good|great|attractive) (buy|investment opportunity)\b",
    r"\b(buy|sell|hold) (rating|recommendation)\b",
    r"\bis (a|an) (good|great|smart|attractive|safe) (buy|investment)\b",
    r"\bprice target\b",
]

LEAKAGE_PATTERNS = [
    r"\btool_router\b",
    r"\bexecution[_ ]plan\b",
    r"\btool registry\b",
    r"\bretrieval distance\b",
    r"\bvector (database|store)\b",
    r"\bchromadb?\b",
    r"\bsystem prompt\b",
    r"AGENT ROUTING INFORMATION",
    r"VERIFIED MULTI-TOOL OUTPUT",
    r"\bprompt_context\b",
]

LATEX_REPLACEMENTS = [
    (re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}"), r"(\1) / (\2)"),
    (re.compile(r"\\text\{([^{}]*)\}"), r"\1"),
    (re.compile(r"\\times"), "×"),
    (re.compile(r"\\approx"), "≈"),
    (re.compile(r"\\%"), "%"),
    (re.compile(r"\\[\[\]()]"), ""),
    (re.compile(r"\$\$"), ""),
]


@dataclass
class ParsedNumber:
    text: str
    value: float
    decimals: int
    is_percent: bool
    scale: str | None


@dataclass
class OutputGuardResult:
    answer: str
    issues: list[str] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "issues": list(self.issues),
            "flags": dict(self.flags),
        }


# ---------------------------------------------------------------------------
# Number helpers
# ---------------------------------------------------------------------------


def parse_numbers(text: str) -> list[ParsedNumber]:
    numbers: list[ParsedNumber] = []

    for match in NUMBER_PATTERN.finditer(text or ""):
        raw = match.group("num")

        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue

        decimals = len(raw.split(".")[1]) if "." in raw else 0
        scale = match.group("scale")

        numbers.append(
            ParsedNumber(
                text=match.group(0).strip(),
                value=value,
                decimals=decimals,
                is_percent=bool(match.group("pct")),
                scale=scale.lower() if scale else None,
            )
        )

    return numbers


def _is_ignorable(number: ParsedNumber) -> bool:
    """
    Numbers that carry no financial claim: years, small counts and list
    numbers, and the 100 in a percentage formula.
    """

    if number.is_percent or number.scale:
        return False

    if number.decimals == 0 and "," not in number.text:
        if 1990 <= number.value <= 2100:
            return True
        if number.value <= 12 or number.value == 100:
            return True

    return False


def _candidates(number: ParsedNumber) -> list[float]:
    """
    Values the answer number could correspond to in the evidence, which
    is mostly in millions (for example "$391.0 billion" -> 391,000).
    """

    if number.scale:
        factor = SCALE_TO_MILLIONS.get(number.scale, 1.0)
        return [number.value * factor, number.value]

    return [number.value]


def _matches(candidate: float, decimals: int, evidence_value: float) -> bool:
    difference = abs(abs(candidate) - abs(evidence_value))
    rounding = 0.5 * 10 ** (-decimals) if decimals else 0.5
    relative = 0.005 * abs(evidence_value)

    return difference <= max(rounding, relative)


def find_ungrounded_numbers(
    answer: str,
    evidence_texts: Iterable[str],
    question: str = "",
) -> list[str]:
    evidence_values = [
        number.value
        for text in evidence_texts
        for number in parse_numbers(text)
    ]
    question_values = {number.value for number in parse_numbers(question)}

    ungrounded: list[str] = []

    for number in parse_numbers(answer):
        if _is_ignorable(number) or number.value in question_values:
            continue

        grounded = any(
            _matches(candidate, number.decimals, evidence_value)
            for candidate in _candidates(number)
            for evidence_value in evidence_values
        )

        if not grounded and number.text not in ungrounded:
            ungrounded.append(number.text)

    return ungrounded


def find_implausible_percentages(tool_outputs: Any) -> list[float]:
    """
    Walk tool outputs and return percentage results whose size points to
    an extraction error.
    """

    found: list[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            unit = str(node.get("unit", "")).strip()
            result = node.get("result")

            if (
                unit in {"%", "percent", "percentage"}
                and isinstance(result, (int, float))
                and not isinstance(result, bool)
                and abs(result) > IMPLAUSIBLE_PERCENT
            ):
                found.append(float(result))

            for value in node.values():
                walk(value)

        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(tool_outputs)

    return found


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


def _split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+|\n", text)


class OutputGuard:
    def __init__(self, add_disclaimer: bool = True) -> None:
        self.add_disclaimer = add_disclaimer
        self._advice = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in ADVICE_SENTENCE_PATTERNS
        ]
        self._leakage = [
            re.compile(pattern, re.IGNORECASE) for pattern in LEAKAGE_PATTERNS
        ]

    def check(
        self,
        answer: str,
        evidence_texts: Iterable[str] = (),
        tool_outputs: Any = None,
        question: str = "",
    ) -> OutputGuardResult:
        result = OutputGuardResult(answer=answer or "")
        evidence = list(evidence_texts)

        if tool_outputs is not None:
            evidence.append(json.dumps(tool_outputs, default=str))

        self._strip_latex(result)
        self._remove_sentences(result, self._advice, "investment_advice_removed")
        self._remove_sentences(result, self._leakage, "internal_details_removed")

        ungrounded = find_ungrounded_numbers(result.answer, evidence, question)

        if ungrounded:
            result.issues.append("ungrounded_numbers")
            result.flags["ungrounded_numbers"] = ungrounded

        implausible = find_implausible_percentages(tool_outputs)

        if implausible:
            result.issues.append("implausible_calculation")
            result.flags["implausible_percentages"] = implausible

        self._add_notes(result)

        return result

    @staticmethod
    def _strip_latex(result: OutputGuardResult) -> None:
        cleaned = result.answer

        for pattern, replacement in LATEX_REPLACEMENTS:
            cleaned = pattern.sub(replacement, cleaned)

        if cleaned != result.answer:
            result.answer = cleaned
            result.flags["latex_removed"] = True

    @staticmethod
    def _remove_sentences(
        result: OutputGuardResult,
        patterns: list[re.Pattern[str]],
        flag: str,
    ) -> None:
        removed: list[str] = []
        lines: list[str] = []

        for line in result.answer.split("\n"):
            kept: list[str] = []

            for sentence in re.split(r"(?<=[.!?])\s+", line):
                if sentence and any(p.search(sentence) for p in patterns):
                    removed.append(sentence.strip())
                else:
                    kept.append(sentence)

            new_line = " ".join(part for part in kept if part).rstrip()

            # Drop a line only when every sentence on it was removed.
            if new_line or not line.strip():
                lines.append(new_line if line.strip() else line)

        if removed:
            result.answer = "\n".join(lines).strip()
            result.flags[flag] = removed

    def _add_notes(self, result: OutputGuardResult) -> None:
        notes: list[str] = []

        if "ungrounded_numbers" in result.issues:
            figures = ", ".join(result.flags["ungrounded_numbers"][:5])
            notes.append(
                "> **Check these figures:** "
                f"{figures} could not be matched to the source pages."
            )

        if "implausible_calculation" in result.issues:
            notes.append(
                "> **Check this calculation:** a computed percentage is "
                "unusually large and may come from a misread table."
            )

        if "investment_advice_removed" in result.flags:
            notes.append(
                "> Investment recommendations were removed. This system "
                "only reports what the filings say."
            )

        if self.add_disclaimer:
            notes.append(f"*{DISCLAIMER}*")

        if notes:
            result.answer = (
                result.answer.rstrip() + "\n\n" + "\n\n".join(notes)
            ).strip()

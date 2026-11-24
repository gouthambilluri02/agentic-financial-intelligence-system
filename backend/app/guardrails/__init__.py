"""
Guardrails for the financial agent.

- InputGuard runs before routing: length, prompt injection, PII redaction,
  unsupported companies, off-topic questions, investment-advice requests.
- OutputGuard runs on every answer: LaTeX cleanup, investment-advice
  removal, leaked internals, number grounding, implausible calculations,
  and a disclaimer.
"""

from backend.app.guardrails.input_guard import (
    InputGuard,
    InputGuardResult,
    load_indexed_companies,
)
from backend.app.guardrails.output_guard import (
    DISCLAIMER,
    OutputGuard,
    OutputGuardResult,
)

__all__ = [
    "DISCLAIMER",
    "InputGuard",
    "InputGuardResult",
    "OutputGuard",
    "OutputGuardResult",
    "load_indexed_companies",
]

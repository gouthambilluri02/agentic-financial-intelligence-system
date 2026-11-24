"""
Tests for the language-model branch of FinancialAgent.process_question().

These cover the path taken when no deterministic answer is available and
the selected tool is not risk analysis, for example a general question or
a report summary. The Ollama client is replaced by a mock, so no model
needs to be running.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from backend.app.tests.test_financial_agent_process_question import (
    build_agent,
    build_chunk,
    configure_retrieval,
)


def build_llm_path_agent(llm_response=None, llm_error=None):
    agent = build_agent()

    agent.intent_detector.detect_intent.return_value = "summary"
    agent.metric_detector.detect_metric.return_value = None
    agent.tool_router.select_tool.return_value = "report_summary"
    agent.execution_planner.create_plan.return_value = [
        "document_retrieval"
    ]

    agent.deterministic_response_builder.build_answer.return_value = None

    agent.prompt_builder.build_system_prompt.return_value = "SYSTEM"
    agent.prompt_builder.build_user_prompt.return_value = "USER"

    agent.ollama_client = MagicMock()

    if llm_error is not None:
        agent.ollama_client.chat.side_effect = llm_error
    else:
        agent.ollama_client.chat.return_value = llm_response or {
            "message": {
                "content": "Apple sells hardware and services.",
            }
        }

    configure_retrieval(
        agent,
        chunks=[build_chunk()],
        plan={"strategy": "semantic"},
        retrieval_sufficient=True,
    )

    return agent


class TestLanguageModelPath:
    def test_general_question_returns_llm_answer(self) -> None:
        agent = build_llm_path_agent()

        response = agent.process_question("Summarize Apple's business.")

        assert response["answer"].startswith(
            "Apple sells hardware and services."
        )
        assert response["deterministic_answer_used"] is False
        assert "calculated_comparison" in response
        assert response["calculated_comparison"] is None
        agent.ollama_client.chat.assert_called_once()

    def test_llm_failure_still_returns_structured_response(self) -> None:
        agent = build_llm_path_agent(
            llm_error=ConnectionError("Ollama is not running"),
        )

        response = agent.process_question("Summarize Apple's business.")

        assert response["answer"].startswith(
            "The financial information was retrieved"
        )
        assert response["sources"]
        assert "calculated_comparison" in response

    def test_calculated_comparison_output_is_returned_on_llm_path(
        self,
    ) -> None:
        agent = build_llm_path_agent()

        calculated_comparison = {
            "success": False,
            "tool": "calculated_comparison",
            "error": "Not enough values.",
        }

        execution_result = (
            agent.tool_executor.execute_plan.return_value
        )
        execution_result["tool_outputs"] = [
            {
                "tool": "calculated_comparison",
                "output": calculated_comparison,
            }
        ]

        response = agent.process_question(
            "Compare Apple and Microsoft revenue growth."
        )

        assert response["calculated_comparison"] == calculated_comparison

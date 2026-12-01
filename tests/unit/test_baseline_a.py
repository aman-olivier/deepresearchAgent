"""Unit tests for Baseline A using a fake chat model (T0.3)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool

from evals.baseline_a import build_baseline_a_agent, run_baseline_a_question


class FakeResearchChatModel(BaseChatModel):
    """Minimal fake chat model supporting tool binding for offline Baseline A tests."""

    responses: list[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-research-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self  # type: ignore[return-value]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


def test_baseline_a_tool_loop_and_metrics() -> None:
    """Verify Baseline A invokes tools and aggregates token/latency metrics."""

    @tool("web_search")
    def fake_search(query: str) -> str:
        """Fake search tool."""
        return f"[1] Official Spec - https://example.com/spec ({query})"

    fake_llm = FakeResearchChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "web_search", "args": {"query": "test topic"}, "id": "call_1"}
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
            ),
            AIMessage(
                content="Verified answer [1].\n\n## Sources\n[1] Official Spec - https://example.com/spec",
                usage_metadata={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180},
            ),
        ]
    )

    agent = build_baseline_a_agent(model=fake_llm, tools=[fake_search])
    result = run_baseline_a_question(agent, question_id="v0-test", question="Explain test topic.")

    assert result.error is None
    assert "Verified answer [1]." in result.answer
    assert result.input_tokens == 250
    assert result.output_tokens == 50
    assert result.latency_seconds >= 0.0

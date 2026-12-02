"""Unit tests for clarify, brief, and plan nodes using fake chat models (T2.2)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END
from pydantic import BaseModel

from dra.nodes.brief import brief_node
from dra.nodes.clarify import clarify_node
from dra.nodes.plan import plan_node
from dra.state import (
    BudgetState,
    ClarificationDecision,
    ResearchBrief,
    ResearchPlan,
    ResearchState,
    ResearchTask,
)


class FakeStructuredChatModel(BaseChatModel):
    """Fake chat model returning pre-built Pydantic structured outputs."""

    structured_response: BaseModel

    @property
    def _llm_type(self) -> str:
        return "fake-structured-chat"

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        return RunnableLambda(lambda _inp: self.structured_response)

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
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


def _empty_state(text: str, **overrides: Any) -> ResearchState:
    base: ResearchState = {
        "messages": [HumanMessage(content=text)],
        "clarification": None,
        "clarification_asked": False,
        "brief": None,
        "plan": None,
        "findings": [],
        "sources": {},
        "gaps": [],
        "verification": None,
        "draft": None,
        "report": None,
        "budget": BudgetState(),
        "iteration": 0,
        "rewrite_count": 0,
        "prompt_hashes": {},
    }
    base.update(overrides)  # type: ignore[typeddict-item]
    return base


async def test_clarify_node_asks_at_most_one_question() -> None:
    """Verify ambiguous queries route to END with a single question."""
    fake = FakeStructuredChatModel(
        structured_response=ClarificationDecision(
            need_clarification=True,
            detected_language="fr",
            question="Quel budget visez-vous ? Et quel cloud ?",
        )
    )
    cmd = await clarify_node(_empty_state("Meilleur framework ?"), {}, model_override=fake)
    assert cmd.goto == END
    assert cmd.update is not None
    assert cmd.update["clarification_asked"] is True
    assert cmd.update["clarification"].question == "Quel budget visez-vous?"
    assert cmd.update["messages"][-1].content == "Quel budget visez-vous?"


async def test_clarify_node_skips_when_already_asked() -> None:
    """Verify clarify routes straight to brief once clarification was already asked."""
    fake = FakeStructuredChatModel(
        structured_response=ClarificationDecision(
            need_clarification=True,
            detected_language="en",
            question="Another question?",
        )
    )
    state = _empty_state("DuckDB vs Polars", clarification_asked=True)
    cmd = await clarify_node(state, {}, model_override=fake)
    assert cmd.goto == "brief"


async def test_brief_node_creates_brief_and_hashes() -> None:
    """Verify brief_node returns structured brief and prompt hashes."""
    fake = FakeStructuredChatModel(
        structured_response=ResearchBrief(
            title="DuckDB vs Polars",
            core_question="Compare DuckDB and Polars.",
            sub_questions=["Performance", "Memory"],
            language="fr",
        )
    )
    out = await brief_node(_empty_state("Compare DuckDB et Polars"), {}, model_override=fake)
    assert out["brief"].title == "DuckDB vs Polars"
    assert out["brief"].language == "fr"
    assert "brief" in out["prompt_hashes"]


async def test_plan_node_bounds_parallel_tasks() -> None:
    """Verify plan_node trims tasks to `max_parallel_researchers`."""
    tasks = [ResearchTask(task_id=f"task-{i}", topic=f"Topic {i}") for i in range(6)]
    fake = FakeStructuredChatModel(
        structured_response=ResearchPlan(tasks=tasks, rationale="Wide sweep")
    )
    state = _empty_state(
        "Test",
        brief=ResearchBrief(title="Test", core_question="Test?"),
    )
    out = await plan_node(
        state,
        {"configurable": {"max_parallel_researchers": 3}},
        model_override=fake,
    )
    assert len(out["plan"].tasks) == 3
    assert out["iteration"] == 0

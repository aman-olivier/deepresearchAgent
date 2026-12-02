"""Unit tests for supervisor parallel wave, gap-loop bounds, and single writer (T2.5/T2.6)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from dra.agents.researcher import ResearcherFindings
from dra.agents.supervisor import assess_gaps_node, research_wave_node
from dra.nodes.finalize import finalize_node
from dra.nodes.write import write_node
from dra.providers.search import MockSearchProvider, SearchResult, make_source_id
from dra.state import (
    BudgetState,
    Finding,
    GapAssessment,
    ResearchBrief,
    ResearchPlan,
    ResearchState,
    ResearchTask,
    Source,
)


class _FakeModel(BaseChatModel):
    structured_response: BaseModel | None = None
    text_response: str = "Report [1].\n\n## Sources\n[1] Docs - https://example.com"
    tool_calls_once: list[dict[str, Any]] | None = None
    _calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-supervisor-writer-llm"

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
        has_tool_result = any(isinstance(m, ToolMessage) for m in messages)
        if self.tool_calls_once and not has_tool_result:
            msg = AIMessage(
                content="",
                tool_calls=self.tool_calls_once,  # type: ignore[arg-type]
                usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40},
            )
        else:
            msg = AIMessage(
                content=self.text_response,
                usage_metadata={"input_tokens": 40, "output_tokens": 20, "total_tokens": 60},
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _state(**overrides: Any) -> ResearchState:
    base: ResearchState = {
        "messages": [HumanMessage(content="Compare A and B")],
        "clarification": None,
        "clarification_asked": False,
        "brief": ResearchBrief(title="A vs B", core_question="Compare A and B.", language="fr"),
        "plan": ResearchPlan(
            tasks=[
                ResearchTask(task_id="t1", topic="Topic A", queries=["A"]),
                ResearchTask(task_id="t2", topic="Topic B", queries=["B"]),
            ]
        ),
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


async def test_research_wave_runs_parallel_tasks_and_tracks_budget() -> None:
    """Verify supervisor executes wave tasks and aggregates findings, sources, and tokens."""
    url = "https://docs.langchain.com/langgraph"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="LangGraph",
                snippet="Durable state graph.",
                score=0.95,
            )
        ]
    )
    res_llm = _FakeModel(
        tool_calls_once=[{"name": "web_search", "args": {"query": "langgraph"}, "id": "tc1"}],
        text_response=f"Notes citing [{sid}]",
    )
    comp_llm = _FakeModel(
        structured_response=ResearcherFindings(
            findings=[
                Finding(claim="LangGraph is durable.", evidence="Docs", source_id=sid),
            ]
        )
    )

    out = await research_wave_node(
        _state(),
        {},
        search_provider=provider,
        researcher_model=res_llm,
        compressor_model=comp_llm,
    )
    assert out["iteration"] == 1
    assert sid in out["sources"]
    assert len(out["findings"]) == 2
    assert out["budget"].input_tokens > 0


async def test_assess_gaps_respects_max_gap_loops() -> None:
    """Verify `assess_gaps_node` stops looping once `max_gap_loops` is reached."""
    fake_judge = _FakeModel(
        structured_response=GapAssessment(
            sufficient=False,
            gaps=["Missing benchmark"],
            follow_up_tasks=[ResearchTask(task_id="gap-1", topic="Benchmark")],
        )
    )
    cmd_continue = await assess_gaps_node(
        _state(iteration=1),
        {"configurable": {"max_gap_loops": 2, "max_supervisor_iterations": 3}},
        model_override=fake_judge,
    )
    assert cmd_continue.goto == "research_wave"

    cmd_stop = await assess_gaps_node(
        _state(iteration=3),
        {"configurable": {"max_gap_loops": 2, "max_supervisor_iterations": 3}},
        model_override=fake_judge,
    )
    assert cmd_stop.goto == "write"


async def test_write_and_finalize_emit_numbered_report_with_limitations() -> None:
    """Verify writer preserves language, adds Sources section, and notes budget limits."""
    sid = "S-12345678"
    st = _state(
        findings=[Finding(claim="Fact A", evidence="Evidence A", source_id=sid)],
        sources={
            sid: Source(
                source_id=sid,
                url="https://example.com/a",
                title="Source A",
                reliability_score=0.9,
            )
        },
        budget=BudgetState(budget_exhausted=True, stop_reason="Cost limit reached"),
    )
    writer_llm = _FakeModel(text_response="# Rapport\n\nFact A est vérifié [1].")
    w_out = await write_node(st, {}, model_override=writer_llm)
    assert "## Sources" in w_out["report"].markdown
    assert "[1] Source A - https://example.com/a" in w_out["report"].markdown
    assert any("Cost limit reached" in lim for lim in w_out["report"].limitations)

    st["report"] = w_out["report"]
    f_out = await finalize_node(st, {})
    assert f_out["messages"][-1].content == w_out["report"].markdown

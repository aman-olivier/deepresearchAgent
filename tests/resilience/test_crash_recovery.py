"""Resilience tests: crash mid-research and resume from checkpoint without redoing work (T3.4)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from dra.agents.researcher import ResearcherFindings
from dra.graph import build_graph
from dra.providers.search import SearchProvider, SearchResult, make_source_id
from dra.state import (
    ClarificationDecision,
    Finding,
    GapAssessment,
    ResearchBrief,
    ResearchPlan,
    ResearchTask,
    VerificationReport,
)


class _CrashOnceSearchProvider(SearchProvider):
    """Search provider that crashes on the first wave/call to simulate process failure."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.calls = 0

    async def search(
        self, query: str, *, max_results: int = 5, recency: str | None = None
    ) -> list[SearchResult]:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("Simulated worker crash mid-research")
        return [
            SearchResult(
                source_id=make_source_id(self.url),
                url=self.url,
                title="Resilient Source",
                snippet="Checkpoint resumed cleanly.",
                score=0.95,
            )
        ]


class _CrashingGapRouterModel(BaseChatModel):
    sid: str
    brief_calls: int = 0
    plan_calls: int = 0
    research_calls: int = 0
    gap_calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "counting-router"

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        def _dispatch(_inp: Any) -> BaseModel:
            if schema is ClarificationDecision:
                return ClarificationDecision(need_clarification=False, detected_language="en")
            if schema is ResearchBrief:
                self.brief_calls += 1
                return ResearchBrief(title="Resilience", core_question="Test crash recovery")
            if schema is ResearchPlan:
                self.plan_calls += 1
                return ResearchPlan(
                    tasks=[ResearchTask(task_id="t1", topic="Topic 1", queries=["resilience"])]
                )
            if schema is GapAssessment:
                self.gap_calls += 1
                if self.gap_calls == 1:
                    raise RuntimeError("Simulated process kill mid-research")
                return GapAssessment(sufficient=True, gaps=[])
            if schema is VerificationReport:
                return VerificationReport(items=[], supported_ratio=1.0, needs_rewrite=False)
            if schema is ResearcherFindings:
                return ResearcherFindings(
                    findings=[
                        Finding(
                            claim="Checkpoint resumed cleanly.",
                            evidence="Observed in test",
                            source_id=self.sid,
                        )
                    ]
                )
            raise ValueError(schema)

        return RunnableLambda(_dispatch)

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
        last_content = str(messages[-1].content) if messages else ""
        if "Suggested initial queries" in last_content:
            self.research_calls += 1
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": "web_search", "args": {"query": "resilience"}, "id": "call_1"}
                ],
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        else:
            msg = AIMessage(
                content="Final report [1].\n\n## Sources\n[1] Resilient Source - https://example.org",
                usage_metadata={"input_tokens": 30, "output_tokens": 15, "total_tokens": 45},
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def test_crash_mid_research_resumes_without_redoing_completed_steps() -> None:
    """Verify resuming a crashed thread skips already-checkpointed brief/plan/research_wave."""
    from dra.providers.search import MockSearchProvider

    url = "https://example.org/resilience"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="Resilient Source",
                snippet="Checkpoint resumed cleanly.",
                score=0.95,
            )
        ]
    )
    model = _CrashingGapRouterModel(sid=sid)
    checkpointer = MemorySaver()
    graph = build_graph(
        checkpointer=checkpointer,
        strong_model=model,
        medium_model=model,
        economy_model=model,
        search_provider=provider,
    )
    cfg = {
        "configurable": {
            "thread_id": "crash-thread-1",
            "allow_clarification": False,
            "max_structured_output_retries": 1,
        }
    }

    # First run: crashes inside assess_gaps after brief, plan, and wave 1 are checkpointed
    try:
        await graph.ainvoke({"messages": [HumanMessage(content="Test recovery")]}, config=cfg)
    except RuntimeError as exc:
        assert "Simulated process kill" in str(exc)

    assert model.brief_calls == 1
    assert model.plan_calls == 1
    assert model.research_calls == 1

    # Resume from last checkpoint with `None` -> must NOT re-run brief, plan, or wave 1
    resumed = await graph.ainvoke(None, config=cfg)
    assert model.brief_calls == 1
    assert model.plan_calls == 1
    assert model.research_calls == 1
    assert resumed["report"] is not None
    assert sid in resumed["sources"]

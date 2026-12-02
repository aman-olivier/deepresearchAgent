"""Human-in-the-loop plan validation tests via LangGraph interrupt & Command(resume=...) (T3.6)."""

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
from langgraph.types import Command
from pydantic import BaseModel

from dra.agents.researcher import ResearcherFindings
from dra.graph import build_graph
from dra.providers.search import MockSearchProvider, SearchResult, make_source_id
from dra.state import (
    ClarificationDecision,
    Finding,
    GapAssessment,
    ResearchBrief,
    ResearchPlan,
    ResearchTask,
    VerificationReport,
)


class _HitlRouterModel(BaseChatModel):
    sid: str

    @property
    def _llm_type(self) -> str:
        return "hitl-router"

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
                return ResearchBrief(title="HITL", core_question="Verify plan approval")
            if schema is ResearchPlan:
                return ResearchPlan(
                    tasks=[ResearchTask(task_id="t1", topic="Original Topic", queries=["q1"])],
                    rationale="Initial plan",
                )
            if schema is GapAssessment:
                return GapAssessment(sufficient=True, gaps=[])
            if schema is VerificationReport:
                return VerificationReport(items=[], supported_ratio=1.0, needs_rewrite=False)
            if schema is ResearcherFindings:
                return ResearcherFindings(
                    findings=[
                        Finding(
                            claim="Approved topic researched.",
                            evidence="Source evidence",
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
        last = str(messages[-1].content) if messages else ""
        if "Suggested initial queries" in last:
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "web_search", "args": {"query": "q1"}, "id": "c1"}],
            )
        else:
            msg = AIMessage(
                content="Approved report [1].\n\n## Sources\n[1] Docs - https://example.org"
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def test_plan_approval_interrupt_and_command_resume() -> None:
    """Verify `require_plan_approval=True` pauses at `plan` and resumes with Command."""
    url = "https://example.org/hitl"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="HITL Docs",
                snippet="Human approval works.",
                score=0.95,
            )
        ]
    )
    model = _HitlRouterModel(sid=sid)
    graph = build_graph(
        checkpointer=MemorySaver(),
        strong_model=model,
        medium_model=model,
        economy_model=model,
        search_provider=provider,
    )
    cfg = {
        "configurable": {
            "thread_id": "hitl-plan-1",
            "allow_clarification": False,
            "require_plan_approval": True,
        }
    }

    paused = await graph.ainvoke({"messages": [HumanMessage(content="Test HITL plan")]}, config=cfg)
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "plan_approval"

    resumed = await graph.ainvoke(
        Command(
            resume={
                "approved": True,
                "tasks": [
                    {"task_id": "t1", "topic": "Human Edited Topic", "queries": ["edited q"]}
                ],
            }
        ),
        config=cfg,
    )
    assert resumed["plan"].tasks[0].topic == "Human Edited Topic"
    assert resumed["report"] is not None
    assert "Approved report [1]" in resumed["report"].markdown

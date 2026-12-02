"""End-to-end integration test for the MVP hybrid graph (T2.6)."""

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


class _ScriptedRouterModel(BaseChatModel):
    """Fake model routing structured schemas and tool-calling/writer turns deterministically."""

    clarify_first_need: bool = False
    clarify_calls: int = 0
    sid: str = ""

    @property
    def _llm_type(self) -> str:
        return "scripted-router-model"

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        def _dispatch(_inp: Any) -> BaseModel:
            if schema is ClarificationDecision:
                self.clarify_calls += 1
                if self.clarify_first_need and self.clarify_calls == 1:
                    return ClarificationDecision(
                        need_clarification=True,
                        detected_language="fr",
                        question="Souhaitez-vous une comparaison technique ou financière ?",
                    )
                return ClarificationDecision(need_clarification=False, detected_language="fr")
            if schema is ResearchBrief:
                return ResearchBrief(
                    title="Comparatif DuckDB vs Polars",
                    core_question="Comparer DuckDB et Polars.",
                    sub_questions=["Architecture", "Mémoire"],
                    language="fr",
                )
            if schema is ResearchPlan:
                return ResearchPlan(
                    tasks=[
                        ResearchTask(
                            task_id="task-1",
                            topic="Architecture & mémoire",
                            queries=["duckdb vs polars"],
                        )
                    ]
                )
            if schema is GapAssessment:
                return GapAssessment(sufficient=True, gaps=[])
            if schema is VerificationReport:
                return VerificationReport(items=[], supported_ratio=1.0, needs_rewrite=False)
            if schema is ResearcherFindings:
                return ResearcherFindings(
                    findings=[
                        Finding(
                            claim="DuckDB exécute du SQL vectorisé out-of-core.",
                            evidence="Documentation officielle DuckDB.",
                            source_id=self.sid,
                        )
                    ]
                )
            raise ValueError(f"Unexpected schema: {schema}")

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
        # Researcher tool-call turn vs Researcher summary vs Writer turn
        last_content = str(messages[-1].content) if messages else ""
        if "Suggested initial queries" in last_content:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {"name": "web_search", "args": {"query": "duckdb vs polars"}, "id": "call_ws"}
                ],
                usage_metadata={"input_tokens": 50, "output_tokens": 15, "total_tokens": 65},
            )
        elif "Write the final, cohesive research report" in last_content:
            msg = AIMessage(
                content=(
                    "# Comparatif DuckDB vs Polars\n\n"
                    "DuckDB exécute du SQL vectorisé out-of-core [1].\n\n"
                    "## Sources\n[1] DuckDB Docs - https://duckdb.org/docs"
                ),
                usage_metadata={"input_tokens": 80, "output_tokens": 35, "total_tokens": 115},
            )
        else:
            msg = AIMessage(
                content=f"Evidence found in [{self.sid}].",
                usage_metadata={"input_tokens": 60, "output_tokens": 20, "total_tokens": 80},
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


async def test_mvp_graph_end_to_end_with_clarification_then_report() -> None:
    """Verify full hybrid workflow: clarify -> user reply -> brief -> plan -> research -> write."""
    url = "https://duckdb.org/docs"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="DuckDB Docs",
                snippet="Out-of-core vectorized SQL engine.",
                score=0.95,
            )
        ]
    )
    scripted = _ScriptedRouterModel(clarify_first_need=True, sid=sid)
    graph = build_graph(
        checkpointer=MemorySaver(),
        strong_model=scripted,
        medium_model=scripted,
        economy_model=scripted,
        search_provider=provider,
    )
    cfg = {"configurable": {"thread_id": "mvp-e2e-1"}}

    # Turn 1: ambiguous query triggers at most 1 clarifying question
    turn1 = await graph.ainvoke(
        {"messages": [HumanMessage(content="Compare DuckDB et Polars")]}, config=cfg
    )
    assert turn1["clarification_asked"] is True
    assert turn1.get("report") is None
    assert "comparaison technique" in str(turn1["messages"][-1].content)

    # Turn 2: user answers clarification -> full pipeline completes with cited report
    turn2 = await graph.ainvoke(
        {"messages": [HumanMessage(content="Comparaison technique")]}, config=cfg
    )
    assert turn2["report"] is not None
    assert "[1]" in turn2["report"].markdown
    assert sid in turn2["sources"]
    assert turn2["budget"].input_tokens > 0

"""Unit tests for the isolated researcher agent and source_id filtering (T2.4)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from dra.agents.researcher import ResearcherFindings, run_researcher_task
from dra.config import Settings
from dra.providers.search import MockSearchProvider, SearchResult, make_source_id
from dra.state import Finding, ResearchBrief, ResearchTask


class _FakeResearcherLLM(BaseChatModel):
    responses: list[AIMessage]
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-researcher-llm"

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
        pos = min(self.idx, len(self.responses) - 1)
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[pos])])


class _FakeCompressorLLM(BaseChatModel):
    structured_response: BaseModel

    @property
    def _llm_type(self) -> str:
        return "fake-compressor-llm"

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        return RunnableLambda(lambda _inp: self.structured_response)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


async def test_researcher_collects_sources_and_drops_hallucinated_ids() -> None:
    """Verify researcher filters out findings referencing unknown source IDs."""
    url = "https://duckdb.org/docs/stable/guides/performance/overview"
    sid = make_source_id(url)
    provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="DuckDB Performance",
                snippet="DuckDB supports out-of-core spilling.",
                score=0.95,
            )
        ]
    )
    researcher_llm = _FakeResearcherLLM(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "web_search", "args": {"query": "duckdb spilling"}, "id": "c1"}
                ],
                usage_metadata={"input_tokens": 50, "output_tokens": 15, "total_tokens": 65},
            ),
            AIMessage(
                content=f"Found evidence in [{sid}]: DuckDB spills to disk.",
                usage_metadata={"input_tokens": 90, "output_tokens": 25, "total_tokens": 115},
            ),
        ]
    )
    compressor_llm = _FakeCompressorLLM(
        structured_response=ResearcherFindings(
            findings=[
                Finding(
                    claim="DuckDB supports out-of-core spilling.",
                    evidence="Documented in official performance overview.",
                    source_id=sid,
                ),
                Finding(
                    claim="Fabricated claim.",
                    evidence="None",
                    source_id="S-FAKE9999",
                ),
            ]
        )
    )

    brief = ResearchBrief(title="DuckDB", core_question="How does DuckDB handle memory?")
    task = ResearchTask(task_id="task-1", topic="Memory spilling", queries=["duckdb spilling"])

    findings, sources, budget = await run_researcher_task(
        task,
        brief,
        settings=Settings(max_tool_calls_per_researcher=5),
        search_provider=provider,
        researcher_model=researcher_llm,
        compressor_model=compressor_llm,
    )

    assert sid in sources
    assert len(findings) == 1
    assert findings[0].source_id == sid
    assert findings[0].sub_topic == "task-1"
    assert budget.input_tokens == 140
    assert budget.output_tokens == 40

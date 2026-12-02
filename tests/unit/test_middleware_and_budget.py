"""Unit tests for middleware stack and deadline/budget enforcement (T3.1/T3.2)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from dra.agents.researcher import run_researcher_task
from dra.config import Settings
from dra.middleware.budget import BudgetGuardMiddleware
from dra.middleware.stack import build_researcher_middleware
from dra.providers.search import MockSearchProvider
from dra.state import ResearchBrief, ResearchTask


class _DummyModel(BaseChatModel):
    called: int = 0

    @property
    def _llm_type(self) -> str:
        return "dummy"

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
        self.called += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


def test_build_researcher_middleware_includes_expected_layers() -> None:
    """Verify full middleware stack construction honors fallback, PII, and HITL flags."""
    settings = Settings(
        model_fallback="openai:gpt-4.1-mini",
        enable_pii_redaction=True,
        max_tool_calls_per_researcher=6,
    )
    stack = build_researcher_middleware(
        settings,
        economy_model=_DummyModel(),
        deadline_epoch=time.time() + 60,
        sensitive_tools={"fetch_page": True},
    )
    types = [type(m) for m in stack]
    assert BudgetGuardMiddleware in types
    assert ModelRetryMiddleware in types
    assert ToolRetryMiddleware in types
    assert ModelFallbackMiddleware in types
    assert ModelCallLimitMiddleware in types
    assert ToolCallLimitMiddleware in types
    assert SummarizationMiddleware in types
    assert PIIMiddleware in types
    assert HumanInTheLoopMiddleware in types


async def test_budget_guard_middleware_stops_expired_researcher() -> None:
    """Verify researcher stops cleanly before calling model when deadline has passed."""
    dummy = _DummyModel()
    brief = ResearchBrief(title="T", core_question="Q?")
    task = ResearchTask(task_id="t1", topic="Subtopic")
    findings, sources, _ = await run_researcher_task(
        task,
        brief,
        settings=Settings(),
        search_provider=MockSearchProvider(),
        researcher_model=dummy,
        compressor_model=dummy,
        deadline_epoch=time.time() - 5.0,
    )
    assert dummy.called == 0
    assert findings == []
    assert sources == {}

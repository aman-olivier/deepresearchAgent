"""Production middleware stack assembly for LangChain `create_agent` (T3.1)."""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    InterruptOnConfig,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.language_models.chat_models import BaseChatModel

from dra.config import Settings
from dra.middleware.budget import BudgetGuardMiddleware


def _supports_fraction_trigger(model: str | BaseChatModel) -> bool:
    if isinstance(model, str):
        return True
    profile = getattr(model, "profile", None)
    return isinstance(profile, dict) and isinstance(profile.get("max_input_tokens"), int)


def build_researcher_middleware(
    settings: Settings,
    *,
    economy_model: str | BaseChatModel,
    deadline_epoch: float | None = None,
    retry_initial_delay: float = 0.5,
    sensitive_tools: dict[str, bool | InterruptOnConfig] | None = None,
) -> list[Any]:
    """Assemble the ordered middleware stack for researcher agents."""
    stack: list[Any] = [
        BudgetGuardMiddleware(deadline_epoch=deadline_epoch),
        ModelRetryMiddleware(
            max_retries=2,
            initial_delay=retry_initial_delay,
            backoff_factor=2.0,
            on_failure="continue",
        ),
        ToolRetryMiddleware(
            max_retries=2,
            initial_delay=retry_initial_delay,
            backoff_factor=2.0,
            on_failure="continue",
        ),
    ]

    if settings.model_fallback:
        stack.append(ModelFallbackMiddleware(settings.model_fallback))

    stack.extend(
        [
            ModelCallLimitMiddleware(
                run_limit=settings.max_tool_calls_per_researcher + 4,
                exit_behavior="end",
            ),
            ToolCallLimitMiddleware(
                run_limit=settings.max_tool_calls_per_researcher,
                exit_behavior="continue",
            ),
            SummarizationMiddleware(
                model=economy_model,
                trigger=("fraction", 0.75)
                if _supports_fraction_trigger(economy_model)
                else ("tokens", 80_000),
                keep=("messages", 12),
            ),
        ]
    )

    if settings.enable_pii_redaction:
        stack.append(
            PIIMiddleware(
                "email",
                strategy="redact",
                apply_to_input=True,
                apply_to_tool_results=True,
            )
        )

    if sensitive_tools:
        stack.append(HumanInTheLoopMiddleware(interrupt_on=sensitive_tools))

    return stack

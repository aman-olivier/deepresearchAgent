"""Verification node (MVP pass-through in Phase 2; full claim verification in Phase 4 T4.1)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from dra.config import Settings
from dra.state import ResearchState, VerificationReport


async def verify_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Validate source registry integrity (expanded with claim auditing in Phase 4 T4.1)."""
    _ = Settings.from_runnable_config(config)
    _ = model_override
    findings = state.get("findings", [])
    sources = state.get("sources", {})
    valid_count = sum(1 for f in findings if f.source_id in sources)
    ratio = round(valid_count / len(findings), 3) if findings else 1.0
    return {
        "verification": VerificationReport(
            items=[],
            supported_ratio=ratio,
            needs_rewrite=False,
            follow_up_gaps=[],
        )
    }


def make_verify_node(model_override: BaseChatModel | None = None) -> Any:
    """Create a `verify` node bound to an optional test model override."""

    async def _node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        return await verify_node(state, config, model_override=model_override)

    return _node

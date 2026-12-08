"""Brief node: transforms conversation into a structured `ResearchBrief` (T2.2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, get_buffer_string
from langchain_core.runnables import RunnableConfig

from dra.config import Settings
from dra.observability.logging import get_logger
from dra.prompts import get_all_prompt_hashes, load_prompt
from dra.providers.knowledge_base import abuild_internal_context_hint
from dra.providers.models import aget_chat_model, invoke_structured
from dra.state import ResearchBrief, ResearchState


async def brief_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> dict[str, Any]:
    """Generate the canonical `ResearchBrief` for the run."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.nodes.brief")
    conversation = get_buffer_string(state.get("messages", []))
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt = load_prompt("brief").format(today=today, conversation=conversation)
    prompt += await abuild_internal_context_hint(settings)

    model = await aget_chat_model("strong", settings=settings, override_model=model_override)
    brief = await invoke_structured(
        model,
        ResearchBrief,
        [HumanMessage(content=prompt)],
        max_retries=settings.max_structured_output_retries,
        config=config,
    )
    logger.info("brief_created", title=brief.title, language=brief.language)
    return {
        "brief": brief,
        "prompt_hashes": state.get("prompt_hashes") or get_all_prompt_hashes(),
    }


def make_brief_node(model_override: BaseChatModel | None = None) -> Any:
    """Create a `brief` node bound to an optional test model override."""

    async def _node(state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        return await brief_node(state, config, model_override=model_override)

    return _node

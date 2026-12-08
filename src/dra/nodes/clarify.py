"""Clarification node: asks at most ONE clarifying question when truly ambiguous (T2.2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, get_buffer_string
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from dra.config import Settings
from dra.observability.logging import get_logger
from dra.prompts import get_all_prompt_hashes, load_prompt
from dra.providers.knowledge_base import abuild_internal_context_hint
from dra.providers.models import aget_chat_model, invoke_structured
from dra.state import ClarificationDecision, ResearchState


def _enforce_single_question(text: str) -> str:
    """Keep at most one concise question if the model emitted multiple."""
    cleaned = " ".join(text.strip().split())
    if "?" not in cleaned:
        return cleaned
    first_q = cleaned.split("?", 1)[0].strip()
    return f"{first_q}?"


async def clarify_node(
    state: ResearchState,
    config: RunnableConfig,
    *,
    model_override: BaseChatModel | None = None,
) -> Command[Literal["brief", "__end__"]]:
    """Analyze the conversation and ask at most one clarifying question if needed."""
    settings = await Settings.afrom_runnable_config(config)
    logger = get_logger("dra.nodes.clarify")
    prompt_hashes = get_all_prompt_hashes()

    if not settings.allow_clarification or state.get("clarification_asked", False):
        logger.info("clarify_skipped", allow=settings.allow_clarification)
        return Command(
            goto="brief",
            update={
                "clarification": ClarificationDecision(need_clarification=False),
                "prompt_hashes": prompt_hashes,
            },
        )

    messages = state.get("messages", [])
    conversation = get_buffer_string(messages)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt = load_prompt("clarify").format(today=today, conversation=conversation)
    prompt += await abuild_internal_context_hint(settings)

    model = await aget_chat_model("strong", settings=settings, override_model=model_override)
    decision = await invoke_structured(
        model,
        ClarificationDecision,
        [HumanMessage(content=prompt)],
        max_retries=settings.max_structured_output_retries,
        config=config,
    )

    if decision.need_clarification and decision.question.strip():
        single_q = _enforce_single_question(decision.question)
        decision = decision.model_copy(update={"question": single_q})
        logger.info("clarification_requested", language=decision.detected_language)
        return Command(
            goto="__end__",
            update={
                "clarification": decision,
                "clarification_asked": True,
                "prompt_hashes": prompt_hashes,
                "messages": [AIMessage(content=single_q)],
            },
        )

    logger.info("clarification_not_needed", language=decision.detected_language)
    return Command(
        goto="brief",
        update={
            "clarification": decision,
            "prompt_hashes": prompt_hashes,
        },
    )


def make_clarify_node(model_override: BaseChatModel | None = None) -> Any:
    """Create a `clarify` node bound to an optional test model override."""

    async def _node(
        state: ResearchState, config: RunnableConfig
    ) -> Command[Literal["brief", "__end__"]]:
        return await clarify_node(state, config, model_override=model_override)

    return _node

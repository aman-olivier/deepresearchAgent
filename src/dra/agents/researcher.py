"""Isolated researcher subagent with bounded tool calls and compression (T2.4)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from dra.config import Settings
from dra.middleware.stack import build_researcher_middleware
from dra.observability.logging import get_logger
from dra.prompts import load_prompt
from dra.providers.knowledge_base import EnterpriseKnowledgeBase, abuild_internal_context_hint
from dra.providers.models import aget_chat_model, invoke_structured
from dra.providers.search import PrivateRetriever, SearchProvider
from dra.state import BudgetState, Finding, ResearchBrief, ResearchTask, Source
from dra.tools.fetch import make_fetch_page_tool
from dra.tools.search import (
    build_search_provider,
    make_academic_search_tool,
    make_internal_list_tool,
    make_internal_read_tool,
    make_internal_search_tool,
    make_web_search_tool,
)
from dra.tools.think import think_tool


class ResearcherFindings(BaseModel):
    """Compressed structured findings returned by a single researcher."""

    findings: list[Finding] = Field(default_factory=list)


def _sum_token_usage(messages: list[BaseMessage]) -> tuple[int, int]:
    in_tok = 0
    out_tok = 0
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.usage_metadata:
            in_tok += int(msg.usage_metadata.get("input_tokens", 0))
            out_tok += int(msg.usage_metadata.get("output_tokens", 0))
    return in_tok, out_tok


async def run_researcher_task(
    task: ResearchTask,
    brief: ResearchBrief,
    *,
    settings: Settings,
    config: RunnableConfig | None = None,
    search_provider: SearchProvider | None = None,
    academic_provider: SearchProvider | None = None,
    private_retriever: PrivateRetriever | None = None,
    researcher_model: BaseChatModel | None = None,
    compressor_model: BaseChatModel | None = None,
    deadline_epoch: float | None = None,
    extra_middleware: list[Any] | None = None,
) -> tuple[list[Finding], dict[str, Source], BudgetState]:
    """Execute one isolated researcher on `task` and return compressed findings + sources."""
    logger = get_logger("dra.agents.researcher", task_id=task.task_id)
    source_sink: dict[str, Source] = {}

    tools: list[Any] = [think_tool]
    if settings.search_scope != "internal":
        provider = search_provider or build_search_provider(settings)
        tools.insert(
            0,
            make_web_search_tool(
                provider, source_sink=source_sink, default_max_results=settings.search_max_results
            ),
        )
        tools.insert(1, make_fetch_page_tool(settings=settings))
        if task.preferred_sources in ("academic", "both"):
            tools.append(
                make_academic_search_tool(
                    source_sink=source_sink,
                    provider=academic_provider or (search_provider if researcher_model else None),
                )
            )

    owned_kb: EnterpriseKnowledgeBase | None = None
    if settings.search_scope in ("internal", "hybrid") or private_retriever is not None:
        if private_retriever is not None:
            active_retriever: PrivateRetriever = private_retriever
        else:
            owned_kb = await asyncio.to_thread(
                EnterpriseKnowledgeBase, settings.knowledge_base_path
            )
            active_retriever = owned_kb
        tools.insert(
            0,
            make_internal_search_tool(
                active_retriever,
                source_sink=source_sink,
                default_top_k=settings.search_max_results,
                zones=settings.knowledge_zones or None,
                owner_id=settings.knowledge_owner_id,
            ),
        )
        if isinstance(active_retriever, EnterpriseKnowledgeBase):
            tools.insert(
                1,
                make_internal_list_tool(
                    active_retriever,
                    zones=settings.knowledge_zones or None,
                    owner_id=settings.knowledge_owner_id,
                ),
            )
            tools.insert(
                2,
                make_internal_read_tool(
                    active_retriever,
                    source_sink=source_sink,
                    zones=settings.knowledge_zones or None,
                    owner_id=settings.knowledge_owner_id,
                ),
            )

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    system_prompt = load_prompt("researcher").format(
        today=today,
        topic=task.topic,
        language=brief.language,
    )

    comp_model = await aget_chat_model(
        "economy", settings=settings, override_model=compressor_model
    )
    mw_stack = build_researcher_middleware(
        settings,
        economy_model=comp_model,
        deadline_epoch=deadline_epoch,
    )
    if extra_middleware:
        mw_stack.extend(extra_middleware)

    model = await aget_chat_model("medium", settings=settings, override_model=researcher_model)
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=mw_stack,
        name=f"researcher-{task.task_id}",
    )

    inventory_hint = ""
    if settings.search_scope in ("internal", "hybrid"):
        if owned_kb is not None:
            inv = await asyncio.to_thread(
                owned_kb.format_inventory,
                zones=settings.knowledge_zones or None,
                owner_id=settings.knowledge_owner_id,
            )
            inventory_hint = f"\nAvailable internal documents:\n{inv}\n"
        elif isinstance(private_retriever, EnterpriseKnowledgeBase):
            inv = await asyncio.to_thread(
                private_retriever.format_inventory,
                zones=settings.knowledge_zones or None,
                owner_id=settings.knowledge_owner_id,
            )
            inventory_hint = f"\nAvailable internal documents:\n{inv}\n"
        else:
            inventory_hint = await abuild_internal_context_hint(settings)

    scope_hint = (
        "INTERNAL-ONLY MODE: External web search is disabled. Use ONLY `internal_search`, "
        "`list_internal_documents`, and `read_internal_document` on the private knowledge base. "
        "For summarization or broad questions, inspect pages via `read_internal_document`.\n"
        if settings.search_scope == "internal"
        else (
            "HYBRID MODE: Query BOTH internal tools (`internal_search`, `read_internal_document`) "
            "and `web_search` (public web).\n"
            if settings.search_scope == "hybrid"
            else ""
        )
    )
    user_prompt = (
        f"Research objective: {brief.core_question}\n"
        f"Your assigned sub-topic ({task.task_id}): {task.topic}\n"
        f"Suggested initial queries: {', '.join(task.queries) or task.topic}\n"
        f"{scope_hint}"
        f"{inventory_hint}"
        "Gather verifiable evidence and cite exact source_id values."
    )

    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=user_prompt)]},
            config=config,
        )
    finally:
        if owned_kb is not None:
            await asyncio.to_thread(owned_kb.close)
    messages: list[BaseMessage] = list(result.get("messages", []))
    raw_notes = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            raw_notes = str(msg.content)
            break

    in_tok, out_tok = _sum_token_usage(messages)

    # Compress raw researcher notes into validated Finding objects referencing discovered sources
    if source_sink and raw_notes:
        sources_list = "\n".join(
            f"- {sid}: {src.title or src.url} ({src.url})" for sid, src in source_sink.items()
        )
        comp_prompt = (
            f"Extract concise, evidence-backed Finding items for sub-topic '{task.topic}'.\n"
            f"ONLY use source_id values from this exact list:\n{sources_list}\n\n"
            f"Researcher notes:\n{raw_notes[:12000]}"
        )
        compressed = await invoke_structured(
            comp_model,
            ResearcherFindings,
            [HumanMessage(content=comp_prompt)],
            max_retries=settings.max_structured_output_retries,
            config=config,
        )
        valid_findings = [
            f.model_copy(update={"sub_topic": f.sub_topic or task.task_id})
            for f in compressed.findings
            if f.source_id in source_sink
        ]
    else:
        valid_findings = []

    logger.info(
        "researcher_completed",
        sources_found=len(source_sink),
        findings_count=len(valid_findings),
        input_tokens=in_tok,
        output_tokens=out_tok,
    )
    budget_delta = BudgetState(
        input_tokens=in_tok,
        output_tokens=out_tok,
        llm_calls=max(1, sum(1 for m in messages if isinstance(m, AIMessage))),
        tool_calls=sum(
            len(m.tool_calls) for m in messages if isinstance(m, AIMessage) and m.tool_calls
        ),
    )
    return valid_findings, source_sink, budget_delta

"""External LangGraph entrypoint (`langgraph.json` -> `dra.graph:graph`) for the hybrid DRA."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from dra.agents.supervisor import make_assess_gaps_node, make_research_wave_node
from dra.config import Settings
from dra.nodes.brief import make_brief_node
from dra.nodes.clarify import make_clarify_node
from dra.nodes.finalize import finalize_node
from dra.nodes.plan import make_plan_node
from dra.nodes.verify import make_verify_node
from dra.nodes.write import make_write_node
from dra.providers.search import PrivateRetriever, SearchProvider
from dra.state import ResearchState


def build_graph(
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
    strong_model: BaseChatModel | None = None,
    medium_model: BaseChatModel | None = None,
    economy_model: BaseChatModel | None = None,
    search_provider: SearchProvider | None = None,
    private_retriever: PrivateRetriever | None = None,
) -> Any:
    """Compile the outer hybrid LangGraph workflow.

    Note: When deployed on LangSmith Deployment, `checkpointer` and `store` MUST remain
    `None` because Agent Server injects managed persistence automatically.
    """
    builder = StateGraph(ResearchState, context_schema=Settings)

    builder.add_node("clarify", make_clarify_node(model_override=strong_model))
    builder.add_node("brief", make_brief_node(model_override=strong_model))
    builder.add_node("plan", make_plan_node(model_override=strong_model))
    builder.add_node(
        "research_wave",
        make_research_wave_node(
            search_provider=search_provider,
            private_retriever=private_retriever,
            researcher_model=medium_model,
            compressor_model=economy_model,
        ),
    )
    builder.add_node("assess_gaps", make_assess_gaps_node(model_override=strong_model))
    builder.add_node("verify", make_verify_node(model_override=strong_model))
    builder.add_node("write", make_write_node(model_override=strong_model))
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "clarify")
    # `clarify` returns Command(goto="brief" | "__end__")
    builder.add_edge("brief", "plan")
    builder.add_edge("plan", "research_wave")
    builder.add_edge("research_wave", "assess_gaps")
    # `assess_gaps` returns Command(goto="research_wave" | "write")
    builder.add_edge("write", "verify")
    # `verify` returns Command(goto="research_wave" | "write" | "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer, store=store)


# Default graph instance consumed by `langgraph.json` / LangSmith Deployment
graph = build_graph()

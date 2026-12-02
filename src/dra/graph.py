"""External LangGraph entrypoint (`langgraph.json` -> `dra.graph:graph`)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.base import BaseStore

from dra.config import Settings


async def health_echo_node(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
    """Minimal Phase 1 echo node verifying graph wiring and per-run config."""
    settings = Settings.from_runnable_config(config)
    last_msg = state["messages"][-1].content if state.get("messages") else ""
    reply = (
        f"[DRA v{settings.app_version} | env={settings.env} | "
        f"model={settings.model_strong}] Received: {last_msg}"
    )
    return {"messages": [AIMessage(content=reply)]}


def build_graph(
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
) -> Any:
    """Compile the outer LangGraph workflow.

    Note: When deployed on LangSmith Deployment, `checkpointer` and `store` MUST remain
    `None` because Agent Server injects managed persistence automatically.
    """
    builder = StateGraph(MessagesState, context_schema=Settings)
    builder.add_node("health_echo", health_echo_node)
    builder.add_edge(START, "health_echo")
    builder.add_edge("health_echo", END)
    return builder.compile(checkpointer=checkpointer, store=store)


# Default graph instance consumed by `langgraph.json` / LangSmith Deployment
graph = build_graph()

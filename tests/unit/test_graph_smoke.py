"""Smoke tests for the outer LangGraph entrypoint (T1.5)."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from dra.graph import build_graph, graph
from dra.observability.tracing import build_trace_config


async def test_minimal_graph_invocation() -> None:
    """Verify default graph runs and honors per-run configurable overrides."""
    cfg = build_trace_config(
        run_id="smoke-t15",
        thread_id="thr-t15",
        configurable={"model_strong": "deepseek:deepseek-chat"},
    )
    out = await graph.ainvoke({"messages": [HumanMessage(content="ping")]}, config=cfg)
    assert len(out["messages"]) == 2
    assert "Received: ping" in str(out["messages"][-1].content)
    assert "deepseek:deepseek-chat" in str(out["messages"][-1].content)


def test_build_graph_supports_custom_checkpointer() -> None:
    """Verify `build_graph` accepts an optional checkpointer for tests/self-host."""
    from langgraph.checkpoint.memory import MemorySaver

    compiled = build_graph(checkpointer=MemorySaver())
    assert compiled is not None

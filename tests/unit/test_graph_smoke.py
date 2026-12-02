"""Smoke tests for the outer LangGraph entrypoint (T1.5 / T2.6)."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

from dra.graph import build_graph, graph


def test_default_graph_compiles_with_expected_nodes() -> None:
    """Verify default `graph` exports all hybrid pipeline nodes without hardcoded checkpointer."""
    assert graph is not None
    node_names = set(graph.nodes.keys())
    assert {
        "clarify",
        "brief",
        "plan",
        "research_wave",
        "assess_gaps",
        "verify",
        "write",
        "finalize",
    }.issubset(node_names)


def test_build_graph_supports_custom_checkpointer() -> None:
    """Verify `build_graph` accepts an optional checkpointer for tests/self-host."""
    compiled = build_graph(checkpointer=MemorySaver())
    assert compiled is not None

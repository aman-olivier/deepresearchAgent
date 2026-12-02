"""Strategic reflection tool for researchers (T2.3)."""

from __future__ import annotations

from langchain_core.tools import tool


@tool("think")
def think_tool(reflection: str) -> str:
    """Record a deliberate reflection step before issuing more searches or finishing."""
    return f"Reflection recorded: {reflection}"

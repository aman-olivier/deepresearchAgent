"""Optional MCP tool adapter loader using `langchain-mcp-adapters` (T2.3)."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool


async def load_mcp_tools(servers: dict[str, dict[str, Any]] | None = None) -> list[BaseTool]:
    """Load tools from configured MCP servers; returns empty list if none configured."""
    if not servers:
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(servers)  # type: ignore[arg-type]
    return list(await client.get_tools())

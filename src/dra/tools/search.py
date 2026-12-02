"""Web and academic search tools returning normalized SearchResult contracts (T2.3)."""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import BaseTool, tool

from dra.config import Settings
from dra.providers.cache import CachedSearchProvider
from dra.providers.search import (
    ArxivSearchProvider,
    FallbackSearchProvider,
    SearchProvider,
    SearchResult,
    TavilySearchProvider,
    search_result_to_source,
)
from dra.security.sanitize import wrap_untrusted_content
from dra.state import Source


def build_search_provider(settings: Settings) -> SearchProvider:
    """Instantiate configured SearchProvider with optional academic fallback and TTL cache."""
    if settings.search_provider == "arxiv":
        provider: SearchProvider = ArxivSearchProvider()
    else:
        tavily_key = settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else None
        primary = TavilySearchProvider(api_key=tavily_key)
        secondary = ArxivSearchProvider() if settings.search_fallback == "arxiv" else None
        provider = FallbackSearchProvider(primary=primary, secondary=secondary)

    if settings.enable_search_cache:
        return CachedSearchProvider(provider)
    return provider


def format_search_results(results: list[SearchResult]) -> str:
    """Format normalized search results cleanly with deterministic `source_id` tags."""
    if not results:
        return "No search results found."
    lines: list[str] = []
    for res in results:
        src = search_result_to_source(res)
        date_str = src.published_date or "unknown"
        isolated = wrap_untrusted_content(src.source_id, src.url, res.snippet)
        lines.append(
            f"[{src.source_id}] {src.title or src.url}\n"
            f"URL: {src.url} | Domain: {src.domain} | Type: {src.source_type} "
            f"| Reliability: {src.reliability_score} | Date: {date_str}\n"
            f"{isolated}"
        )
    return "\n\n".join(lines)


def make_web_search_tool(
    provider: SearchProvider,
    source_sink: dict[str, Source] | None = None,
    *,
    default_max_results: int = 5,
) -> BaseTool:
    """Create an async `web_search` tool recording discovered Sources into `source_sink`."""

    @tool("web_search")
    async def web_search(
        query: str,
        max_results: int = default_max_results,
        recency: Literal["day", "week", "month", "year"] | None = None,
    ) -> str:
        """Search the web and return normalized results tagged by deterministic source_id."""
        bounded_max = max(1, min(10, max_results))
        results = await provider.search(query, max_results=bounded_max, recency=recency)
        if source_sink is not None:
            for item in results:
                src = search_result_to_source(item)
                prev = source_sink.get(src.source_id)
                if prev is None or src.reliability_score >= prev.reliability_score:
                    source_sink[src.source_id] = src
        return format_search_results(results)

    return web_search


def make_academic_search_tool(
    source_sink: dict[str, Source] | None = None,
    *,
    provider: SearchProvider | None = None,
) -> BaseTool:
    """Create an async `academic_search` tool backed by arXiv."""
    arxiv = provider or ArxivSearchProvider()

    @tool("academic_search")
    async def academic_search(query: str, max_results: int = 5) -> str:
        """Search academic preprints on arXiv and return abstracts tagged by source_id."""
        bounded_max = max(1, min(10, max_results))
        results = await arxiv.search(query, max_results=bounded_max)
        if source_sink is not None:
            for item in results:
                src = search_result_to_source(item)
                source_sink[src.source_id] = src
        return format_search_results(results)

    return academic_search

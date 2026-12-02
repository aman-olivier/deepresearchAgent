"""Unit tests for SearchProvider, fetch_page, SSRF protection, and sanitization (T2.3)."""

from __future__ import annotations

import httpx
import pytest

from dra.config import Settings
from dra.providers.search import (
    BudgetedSearchProvider,
    DuckDuckGoSearchProvider,
    FallbackSearchProvider,
    MockSearchProvider,
    SearchProvider,
    SearchResult,
    classify_domain,
    make_source_id,
)
from dra.security.sanitize import html_to_clean_text, wrap_untrusted_content
from dra.security.ssrf import UnsafeURLError, validate_public_url
from dra.state import Source
from dra.tools.fetch import fetch_page_content
from dra.tools.search import build_search_provider, close_search_provider, make_web_search_tool
from dra.tools.think import think_tool


class _FailingSearchProvider(SearchProvider):
    async def search(
        self, query: str, *, max_results: int = 5, recency: str | None = None
    ) -> list[SearchResult]:
        raise RuntimeError("Primary search outage")


async def test_web_search_tool_records_sources_and_formats() -> None:
    """Verify `web_search` populates `source_sink` with deterministic IDs."""
    url = "https://docs.langchain.com/oss/python/langgraph"
    canned = [
        SearchResult(
            source_id=make_source_id(url),
            url=url,
            title="LangGraph Docs",
            snippet="LangGraph supports durable execution.",
            score=0.95,
        )
    ]
    sink: dict[str, Source] = {}
    tool = make_web_search_tool(MockSearchProvider(canned), source_sink=sink)
    out = await tool.ainvoke({"query": "langgraph durable execution"})

    sid = make_source_id(url)
    assert sid in sink
    assert sink[sid].source_type == "official"
    assert f'<untrusted_web_content source_id="{sid}"' in out


async def test_fallback_search_provider_recovers_on_primary_failure() -> None:
    """Verify `FallbackSearchProvider` switches to secondary when primary raises."""
    canned = [
        SearchResult(
            source_id="S-1",
            url="https://arxiv.org/abs/2401.00001",
            title="Paper",
            snippet="Abstract",
            source_type="academic",
        )
    ]
    provider = FallbackSearchProvider(_FailingSearchProvider(), MockSearchProvider(canned))
    res = await provider.search("test")
    assert len(res) == 1
    assert res[0].source_id == "S-1"


def test_ssrf_blocks_private_metadata_and_file_schemes() -> None:
    """Verify SSRF validator blocks local, metadata, private IPs, and non-HTTP schemes."""
    for bad in [
        "file:///etc/passwd",
        "http://127.0.0.1:8080/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://10.0.0.1/internal",
        "http://localhost:5432/",
    ]:
        try:
            validate_public_url(bad, resolve_dns=False)
        except UnsafeURLError:
            continue
        raise AssertionError(f"Expected UnsafeURLError for {bad}")


def test_classify_domain_and_html_sanitize() -> None:
    """Verify domain scoring and script stripping + untrusted wrapping."""
    _, t_acad, s_acad = classify_domain("https://arxiv.org/abs/2401.00001")
    _, t_sec, s_sec = classify_domain("https://medium.com/some-post")
    assert t_acad == "academic"
    assert t_sec == "secondary"
    assert s_acad > s_sec

    cleaned = html_to_clean_text("<html><script>alert(1)</script><p>Hello <b>World</b></p></html>")
    assert "alert(1)" not in cleaned
    assert "Hello World" in cleaned
    wrapped = wrap_untrusted_content("S-1", "https://example.com", cleaned)
    assert wrapped.startswith('<untrusted_web_content source_id="S-1"')


async def test_fetch_page_content_handles_html_redirects_and_limits() -> None:
    """Verify `fetch_page_content` extracts clean HTML and blocks unsafe redirects/sizes."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/redirect-local":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        if request.url.path == "/huge":
            return httpx.Response(200, text="x" * 20_000, headers={"content-type": "text/html"})
        return httpx.Response(
            200,
            text="<html><body><h1>Title</h1><p>Useful body.</p></body></html>",
            headers={"content-type": "text/html"},
        )

    transport = httpx.MockTransport(handler)
    cfg = Settings(fetch_max_bytes=10_000)

    ok_page = await fetch_page_content(
        "https://93.184.216.34/article",
        settings=cfg,
        transport=transport,
        resolve_dns=False,
    )
    assert ok_page.ok is True
    assert "Useful body." in ok_page.content
    assert "<untrusted_web_content" in ok_page.content

    blocked = await fetch_page_content(
        "https://93.184.216.34/redirect-local",
        settings=cfg,
        transport=transport,
        resolve_dns=False,
    )
    assert blocked.ok is False
    assert blocked.error_kind == "Blocked"

    too_large = await fetch_page_content(
        "https://93.184.216.34/huge",
        settings=cfg,
        transport=transport,
        resolve_dns=False,
    )
    assert too_large.ok is False
    assert too_large.error_kind == "TooLarge"


def test_think_tool_records_reflection() -> None:
    """Verify `think_tool` returns confirmation string."""
    res = think_tool.invoke({"reflection": "Need primary arXiv source."})
    assert "Need primary arXiv source." in res


async def test_budgeted_search_provider_and_duckduckgo_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-run search cap and automatic fallback to DuckDuckGo when primary fails."""
    canned = [
        SearchResult(
            source_id="S-ddg",
            url="https://duckdb.org",
            title="DuckDB",
            snippet="Analytical DB",
            score=0.85,
        )
    ]
    inner = FallbackSearchProvider(_FailingSearchProvider(), MockSearchProvider(canned))
    budgeted = BudgetedSearchProvider(inner, max_calls=2)
    tool = make_web_search_tool(budgeted, source_sink={})

    out1 = await tool.ainvoke({"query": "q1"})
    out2 = await tool.ainvoke({"query": "q2"})
    out3 = await tool.ainvoke({"query": "q3"})

    assert "DuckDB" in out1 and "DuckDB" in out2
    assert budgeted.calls_used == 2
    assert budgeted.limit_reached is True
    assert "quota for this run is reached" in out3.lower()

    class _FakeDDGS:
        def text(self, query: str, **_kwargs: object) -> list[dict[str, str]]:
            return [{"href": "https://pola.rs", "title": f"Polars {query}", "body": "Fast DF"}]

    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", _FakeDDGS)
    ddg = DuckDuckGoSearchProvider()
    ddg_res = await ddg.search("polars", max_results=3, recency="week")
    assert len(ddg_res) == 1 and ddg_res[0].url == "https://pola.rs"

    cfg = Settings(
        search_provider="duckduckgo",
        enable_search_cache=False,
        max_web_searches_per_run=4,
    )
    built = build_search_provider(cfg)
    assert isinstance(built, BudgetedSearchProvider)
    assert built.max_calls == 4
    close_search_provider(built)

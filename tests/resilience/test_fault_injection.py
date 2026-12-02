"""Resilience tests with fault injection (429, timeouts, empty pages, provider fallback) (T3.5)."""

from __future__ import annotations

import httpx

from dra.config import Settings
from dra.providers.search import (
    FallbackSearchProvider,
    MockSearchProvider,
    SearchProvider,
    SearchResult,
    make_source_id,
)
from dra.tools.fetch import fetch_page_content


class _FlakyPrimarySearchProvider(SearchProvider):
    """Simulates transient 429 rate limits and outages."""

    def __init__(self, fail_always: bool = False) -> None:
        self.fail_always = fail_always
        self.calls = 0

    async def search(
        self, query: str, *, max_results: int = 5, recency: str | None = None
    ) -> list[SearchResult]:
        self.calls += 1
        if self.fail_always or self.calls % 2 == 1:
            raise httpx.HTTPStatusError(
                "429 Too Many Requests",
                request=httpx.Request("POST", "https://api.tavily.com/search"),
                response=httpx.Response(429),
            )
        return [
            SearchResult(
                source_id=make_source_id("https://docs.python.org/3/"),
                url="https://docs.python.org/3/",
                title="Python Docs",
                snippet="Official documentation.",
                score=0.9,
            )
        ]


async def test_fault_injection_search_and_fetch_exceeds_99_percent_completion() -> None:
    """Inject 429s, timeouts, and empty pages across 100 runs; verify >= 99% completion."""
    fallback = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=make_source_id("https://arxiv.org/abs/2401.00001"),
                url="https://arxiv.org/abs/2401.00001",
                title="Fallback Paper",
                snippet="Fallback abstract.",
                score=0.9,
                source_type="academic",
            )
        ]
    )
    provider = FallbackSearchProvider(_FlakyPrimarySearchProvider(fail_always=False), fallback)

    def faulty_transport(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/429":
            return httpx.Response(429, text="Rate limited")
        if path == "/timeout":
            raise httpx.ReadTimeout("Simulated read timeout")
        if path == "/empty":
            return httpx.Response(200, text="", headers={"content-type": "text/html"})
        return httpx.Response(200, text="<p>Valid page</p>", headers={"content-type": "text/html"})

    transport = httpx.MockTransport(faulty_transport)
    cfg = Settings()

    completed = 0
    total = 100
    for i in range(total):
        results = await provider.search(f"query-{i}")
        assert len(results) >= 1

        path = ["/429", "/timeout", "/empty", "/ok"][i % 4]
        page = await fetch_page_content(
            f"https://93.184.216.34{path}",
            settings=cfg,
            transport=transport,
            resolve_dns=False,
        )
        # Every failure must produce a typed error without raising an unhandled exception
        if path == "/ok":
            assert page.ok is True
        elif path == "/429":
            assert page.ok is False and page.error_kind == "HttpError"
        elif path == "/timeout":
            assert page.ok is False and page.error_kind == "Timeout"
        elif path == "/empty":
            assert page.ok is True and page.content != ""
        completed += 1

    assert completed / total >= 0.99

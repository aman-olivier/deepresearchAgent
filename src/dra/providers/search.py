"""SearchProvider and Retriever abstractions with Tavily, arXiv, and Mock providers (T2.3)."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from dra.state import Source


class SearchResult(BaseModel):
    """Normalized search result contract returned by any SearchProvider."""

    source_id: str
    url: str
    title: str
    snippet: str
    published_date: str | None = None
    score: float = Field(default=0.5, ge=0.0, le=1.0)
    source_type: Literal["official", "academic", "news", "secondary", "unknown"] = "unknown"


def make_source_id(url: str) -> str:
    """Generate a deterministic collision-free source_id from canonical URL."""
    digest = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:8]
    return f"S-{digest}"


def classify_domain(
    url: str,
) -> tuple[str, Literal["official", "academic", "news", "secondary", "unknown"], float]:
    """Heuristically classify domain type and base reliability score."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    if not host:
        return "", "unknown", 0.3
    if host in {
        "arxiv.org",
        "scholar.google.com",
        "semanticscholar.org",
        "pubmed.ncbi.nlm.nih.gov",
    } or host.endswith((".edu", ".ac.uk", ".gov", ".europa.eu")):
        return host, "academic", 0.92
    if (
        host.startswith("docs.")
        or "/docs" in url
        or host
        in {
            "github.com",
            "python.org",
            "langchain.com",
            "docs.langchain.com",
            "ethereum.org",
            "solana.com",
            "duckdb.org",
            "pola.rs",
        }
    ):
        return host, "official", 0.9
    if host in {"reuters.com", "apnews.com", "ft.com", "nature.com", "science.org", "nejm.org"}:
        return host, "news", 0.85
    if host in {"medium.com", "dev.to", "towardsdatascience.com"}:
        return host, "secondary", 0.45
    return host, "unknown", 0.65


def search_result_to_source(res: SearchResult) -> Source:
    """Convert a normalized SearchResult into a `Source` state object."""
    domain, inferred_type, base_rel = classify_domain(res.url)
    source_type = res.source_type if res.source_type != "unknown" else inferred_type
    reliability = round(min(1.0, max(0.0, 0.6 * base_rel + 0.4 * res.score)), 3)
    return Source(
        source_id=res.source_id,
        url=res.url,
        title=res.title,
        snippet=res.snippet,
        published_date=res.published_date,
        domain=domain,
        reliability_score=reliability,
        source_type=source_type,
    )


class SearchProvider(ABC):
    """Abstract interface for web and academic search engines."""

    @abstractmethod
    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        """Execute a search query and return normalized results."""


class PrivateRetriever(ABC):
    """Reserved interface for private/enterprise retrieval in v2+ (Section 2)."""

    @abstractmethod
    async def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchResult]:
        """Retrieve internal documents matching `query`."""


class TavilySearchProvider(SearchProvider):
    """SearchProvider backed by Tavily Async API."""

    def __init__(self, api_key: str | None = None) -> None:
        from tavily import AsyncTavilyClient

        self._client = AsyncTavilyClient(api_key=api_key)

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        kwargs: dict[str, object] = {
            "max_results": max_results,
            "include_raw_content": False,
        }
        if recency in ("day", "week", "month", "year"):
            kwargs["time_range"] = recency
        resp = await self._client.search(query, **kwargs)  # type: ignore[arg-type]
        out: list[SearchResult] = []
        for item in resp.get("results", []):
            url = str(item.get("url", "")).strip()
            if not url:
                continue
            raw_score = float(item.get("score", 0.6) or 0.6)
            score = max(0.0, min(1.0, raw_score))
            out.append(
                SearchResult(
                    source_id=make_source_id(url),
                    url=url,
                    title=str(item.get("title", "")),
                    snippet=str(item.get("content", ""))[:1500],
                    published_date=item.get("published_date"),
                    score=score,
                )
            )
        return out


class ArxivSearchProvider(SearchProvider):
    """Academic SearchProvider querying the official arXiv Atom API."""

    API_URL = "https://export.arxiv.org/api/query"

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.get(self.API_URL, params=params)
            resp.raise_for_status()

        root = ET.fromstring(resp.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        results: list[SearchResult] = []
        for entry in root.findall("atom:entry", ns):
            url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            title = " ".join(
                (entry.findtext("atom:title", default="", namespaces=ns) or "").split()
            )
            summary = " ".join(
                (entry.findtext("atom:summary", default="", namespaces=ns) or "").split()
            )
            published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:10]
            if not url:
                continue
            results.append(
                SearchResult(
                    source_id=make_source_id(url),
                    url=url,
                    title=title,
                    snippet=summary[:1500],
                    published_date=published or None,
                    score=0.9,
                    source_type="academic",
                )
            )
        return results


class FallbackSearchProvider(SearchProvider):
    """Resilient SearchProvider that falls back to a secondary provider on failure."""

    def __init__(self, primary: SearchProvider, secondary: SearchProvider | None = None) -> None:
        self.primary = primary
        self.secondary = secondary

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        try:
            return await self.primary.search(query, max_results=max_results, recency=recency)
        except Exception:
            if self.secondary is None:
                raise
            return await self.secondary.search(query, max_results=max_results, recency=recency)


class MockSearchProvider(SearchProvider):
    """Deterministic in-memory SearchProvider for offline unit and integration tests."""

    def __init__(self, canned: list[SearchResult] | None = None) -> None:
        self._canned = canned or []

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        return self._canned[:max_results]

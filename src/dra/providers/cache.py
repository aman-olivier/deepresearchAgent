"""TTL search cache wrapper to cut duplicate API and LLM costs (T8.3)."""

from __future__ import annotations

import time

from dra.providers.search import SearchProvider, SearchResult


class CachedSearchProvider(SearchProvider):
    """In-memory TTL cache wrapping any `SearchProvider`."""

    def __init__(self, inner: SearchProvider, *, ttl_seconds: float = 900.0) -> None:
        self.inner = inner
        self.ttl_seconds = ttl_seconds
        self._cache: dict[tuple[str, int, str | None], tuple[float, list[SearchResult]]] = {}
        self.hits = 0
        self.misses = 0

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        key = (query.strip().lower(), max_results, recency)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and (now - cached[0]) < self.ttl_seconds:
            self.hits += 1
            return list(cached[1])

        self.misses += 1
        results = await self.inner.search(query, max_results=max_results, recency=recency)
        self._cache[key] = (now, list(results))
        return results

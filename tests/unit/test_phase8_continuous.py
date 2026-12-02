"""Unit tests for Phase 8: online eval sampling, A/B ranking, TTL cache, and memory (T8)."""

from __future__ import annotations

import random
from pathlib import Path

from langgraph.store.memory import InMemoryStore

from dra.observability.online_eval import evaluate_online_sample
from dra.providers.cache import CachedSearchProvider
from dra.providers.memory import UserPreferences, load_user_preferences, save_user_preferences
from dra.providers.search import MockSearchProvider, SearchResult
from evals.ab_experiments import VariantMetrics, rank_ab_variants


def test_online_sampling_and_ab_ranking() -> None:
    """Verify deterministic online sampling and A/B quality/cost ranking."""
    sampled = evaluate_online_sample(
        run_id="r-1",
        question="Q",
        category="comparatif",
        language="fr",
        answer="Réponse [1].\n\n## Sources\n[1] Docs - https://duckdb.org",
        sample_rate=1.0,
        rng=random.Random(42),
    )
    assert sampled is not None and sampled["deterministic_passed"] is True

    skipped = evaluate_online_sample(
        run_id="r-2",
        question="Q",
        category="comparatif",
        language="fr",
        answer="x",
        sample_rate=0.0,
    )
    assert skipped is None

    ranked = rank_ab_variants(
        [
            VariantMetrics("expensive_4_waves", 0.94, 0.45, 240.0, 1.0),
            VariantMetrics("calibrated_2_waves", 0.94, 0.12, 120.0, 1.0),
            VariantMetrics("cheap_below_bar", 0.85, 0.03, 38.0, 0.75),
        ]
    )
    assert ranked[0]["name"] == "calibrated_2_waves"
    assert ranked[-1]["name"] == "cheap_below_bar"


async def test_cached_search_provider_and_long_term_memory(tmp_path: Path) -> None:
    """Verify search TTL cache (memory + disk) avoids duplicate calls and persists."""
    inner = MockSearchProvider(
        canned=[SearchResult(source_id="S-1", url="https://a.org", title="A", snippet="x")]
    )
    db_file = tmp_path / "search_cache.sqlite"
    cached = CachedSearchProvider(inner, ttl_seconds=60.0, cache_path=db_file)
    r1 = await cached.search("duckdb", max_results=5)
    r2 = await cached.search("DuckDB", max_results=5)
    assert len(r1) == len(r2) == 1
    assert cached.misses == 1 and cached.hits == 1
    cached.close()

    # Second instance reading the same SQLite cache file must hit disk without calling inner
    class _ExplodingProvider(MockSearchProvider):
        async def search(
            self, query: str, *, max_results: int = 5, recency: str | None = None
        ) -> list[SearchResult]:
            raise AssertionError("Should be served from disk cache")

    cached_restarted = CachedSearchProvider(
        _ExplodingProvider(), ttl_seconds=60.0, cache_path=db_file
    )
    r3 = await cached_restarted.search("duckdb", max_results=5)
    assert len(r3) == 1 and r3[0].source_id == "S-1"
    assert cached_restarted.hits == 1 and cached_restarted.misses == 0
    cached_restarted.close()

    store = InMemoryStore()
    prefs = UserPreferences(preferred_language="fr", trusted_domains=["arxiv.org"])
    await save_user_preferences(store, "user-1", prefs)
    loaded = await load_user_preferences(store, "user-1")
    assert loaded.preferred_language == "fr"
    assert loaded.trusted_domains == ["arxiv.org"]

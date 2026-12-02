"""Concurrency load & light chaos test simulating N_JOBS_PER_WORKER=5 (T6.6)."""

from __future__ import annotations

import asyncio
import time

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from dra.graph import build_graph
from dra.providers.search import MockSearchProvider, SearchProvider, SearchResult, make_source_id


class _ChaosSearchProvider(SearchProvider):
    """Injects jittered latency and occasional transient errors under load."""

    def __init__(self, inner: SearchProvider) -> None:
        self.inner = inner
        self.calls = 0

    async def search(
        self, query: str, *, max_results: int = 5, recency: str | None = None
    ) -> list[SearchResult]:
        self.calls += 1
        await asyncio.sleep(0.01)
        if self.calls % 7 == 0:
            raise TimeoutError("Simulated transient search blip")
        return await self.inner.search(query, max_results=max_results, recency=recency)


async def test_concurrent_load_and_chaos_under_worker_cap() -> None:
    """Verify 10 concurrent runs bounded by N_JOBS_PER_WORKER=5 complete cleanly."""
    from tests.integration.test_mvp_graph import _ScriptedRouterModel

    url = "https://docs.langchain.com/langgraph"
    sid = make_source_id(url)
    base_provider = MockSearchProvider(
        canned=[
            SearchResult(
                source_id=sid,
                url=url,
                title="LangGraph Docs",
                snippet="Durable execution.",
                score=0.95,
            )
        ]
    )
    chaos_provider = _ChaosSearchProvider(base_provider)

    n_jobs_per_worker = 5
    sem = asyncio.Semaphore(n_jobs_per_worker)

    async def _run_job(idx: int) -> bool:
        async with sem:
            router = _ScriptedRouterModel(clarify_first_need=False, sid=sid)
            graph = build_graph(
                checkpointer=MemorySaver(),
                strong_model=router,
                medium_model=router,
                economy_model=router,
                search_provider=chaos_provider,
            )
            cfg = {"configurable": {"thread_id": f"load-{idx}", "allow_clarification": False}}
            out = await graph.ainvoke(
                {"messages": [HumanMessage(content=f"Load query {idx}")]}, config=cfg
            )
            return out.get("report") is not None

    start = time.perf_counter()
    results = await asyncio.gather(*(_run_job(i) for i in range(10)))
    elapsed = time.perf_counter() - start
    assert sum(results) == 10
    assert elapsed < 30.0

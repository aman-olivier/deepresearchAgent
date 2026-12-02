"""Locust load test targeting LangGraph Agent Server `/ok` and `/runs/wait` (T6.6)."""

from __future__ import annotations

from locust import HttpUser, between, task  # type: ignore[import-not-found]


class ResearchAgentUser(HttpUser):
    """Simulated API client submitting research queries against Agent Server."""

    wait_time = between(1, 3)

    @task(3)
    def health_check(self) -> None:
        self.client.get("/ok")

    @task(1)
    def submit_stateless_research(self) -> None:
        self.client.post(
            "/runs/wait",
            json={
                "assistant_id": "deep_research_agent",
                "input": {
                    "messages": [{"role": "user", "content": "Compare DuckDB and Polars briefly."}]
                },
                "config": {
                    "configurable": {
                        "allow_clarification": False,
                        "max_parallel_researchers": 2,
                        "max_gap_loops": 0,
                    }
                },
            },
            timeout=120,
        )

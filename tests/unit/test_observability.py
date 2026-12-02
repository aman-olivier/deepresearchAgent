"""Unit tests for structured logging correlation and LangSmith trace config (T1.3)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dra.config import Settings
from dra.observability.logging import bind_run_context, configure_logging, get_logger
from dra.observability.tracing import build_trace_config, get_git_sha


def test_bind_run_context_propagates_correlation_ids(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify `run_id` and `thread_id` appear in JSON structured logs and unbind cleanly."""
    configure_logging(log_level="INFO", json_logs=True)
    logger = get_logger("test")
    with bind_run_context(run_id="run-123", thread_id="thr-456"):
        logger.info("step_started", node="clarify")

    captured = capsys.readouterr().out.strip().splitlines()
    assert len(captured) == 1
    payload: dict[str, Any] = json.loads(captured[0])
    assert payload["event"] == "step_started"
    assert payload["run_id"] == "run-123"
    assert payload["thread_id"] == "thr-456"
    assert payload["node"] == "clarify"

    logger.info("after_context")
    after_line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "run_id" not in after_line
    assert "thread_id" not in after_line


def test_build_trace_config_contains_tags_and_metadata() -> None:
    """Verify LangSmith trace config includes env, version, git_sha, and thread_id."""
    settings = Settings(env="staging", app_version="0.1.0", deployment_mode="langsmith")
    cfg = build_trace_config(
        run_id="run-abc",
        thread_id="thr-xyz",
        settings=settings,
        extra_tags=["eval"],
        extra_metadata={"case_id": "v0-01"},
    )
    tags = cfg.get("tags", [])
    metadata = cfg.get("metadata", {})
    configurable = cfg.get("configurable", {})
    assert "env:staging" in tags
    assert "version:0.1.0" in tags
    assert "eval" in tags
    assert metadata["git_sha"] == get_git_sha()
    assert metadata["run_id"] == "run-abc"
    assert metadata["thread_id"] == "thr-xyz"
    assert metadata["case_id"] == "v0-01"
    assert configurable["thread_id"] == "thr-xyz"

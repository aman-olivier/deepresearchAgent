"""LangSmith tracing metadata, tags, and git SHA helpers (T1.3)."""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from typing import Any

from langchain_core.runnables import RunnableConfig

from dra.config import Settings, get_settings


@lru_cache(maxsize=1)
def get_git_sha() -> str:
    """Return short current git commit SHA, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        return out or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def configure_langsmith_env(settings: Settings | None = None) -> None:
    """Propagate LangSmith settings into environment variables when enabled."""
    cfg = settings or get_settings()
    if cfg.langsmith_tracing:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", cfg.langsmith_project)
        if cfg.langsmith_api_key is not None:
            os.environ.setdefault("LANGSMITH_API_KEY", cfg.langsmith_api_key.get_secret_value())


def build_trace_config(
    *,
    run_id: str | None = None,
    thread_id: str | None = None,
    settings: Settings | None = None,
    extra_tags: list[str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
    configurable: dict[str, Any] | None = None,
) -> RunnableConfig:
    """Build a `RunnableConfig` enriched with LangSmith tags, metadata, and thread_id."""
    cfg = settings or get_settings()
    git_sha = get_git_sha()
    tags = [
        f"env:{cfg.env}",
        f"version:{cfg.app_version}",
        f"deployment:{cfg.deployment_mode}",
    ]
    if extra_tags:
        tags.extend(extra_tags)

    metadata: dict[str, Any] = {
        "env": cfg.env,
        "version": cfg.app_version,
        "git_sha": git_sha,
        "model_strong": cfg.model_strong,
        "model_medium": cfg.model_medium,
        "model_economy": cfg.model_economy,
    }
    if run_id:
        metadata["run_id"] = run_id
    if thread_id:
        metadata["thread_id"] = thread_id
    if extra_metadata:
        metadata.update(extra_metadata)

    conf: dict[str, Any] = dict(configurable or {})
    if thread_id:
        conf.setdefault("thread_id", thread_id)

    result: RunnableConfig = {
        "tags": tags,
        "metadata": metadata,
        "configurable": conf,
    }
    if run_id:
        result["run_name"] = f"dra-{cfg.env}"
    return result

"""Structured logging with `run_id` and `thread_id` correlation via structlog (T1.3)."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import structlog


def configure_logging(log_level: str = "INFO", json_logs: bool = False) -> None:
    """Configure structlog and stdlib logging once for the process."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=level, force=True)
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str = "dra", **initial_values: Any) -> structlog.stdlib.BoundLogger:
    """Return a bound structlog logger."""
    return structlog.get_logger(name, **initial_values)


@contextmanager
def bind_run_context(
    run_id: str | None = None,
    thread_id: str | None = None,
    **extra: Any,
) -> Iterator[None]:
    """Bind correlation identifiers (`run_id`, `thread_id`) for the current async/sync scope."""
    payload: dict[str, Any] = {k: v for k, v in extra.items() if v is not None}
    if run_id is not None:
        payload["run_id"] = run_id
    if thread_id is not None:
        payload["thread_id"] = thread_id
    structlog.contextvars.bind_contextvars(**payload)
    try:
        yield
    finally:
        if payload:
            structlog.contextvars.unbind_contextvars(*payload.keys())


if not structlog.is_configured():
    configure_logging()

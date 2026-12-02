"""Data privacy, PII redaction, retention policy, audit log, and deletion helpers (T5.4)."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from dra.observability.logging import get_logger

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(
    r"\b(sk-[A-Za-z0-9_-]{8,}|tvly-[A-Za-z0-9_-]{8,}|lsv2_[A-Za-z0-9_-]{8,})\b"
)


def redact_sensitive_text(text: str) -> str:
    """Redact emails and known API key patterns before logging or persistence."""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _API_KEY_RE.sub("[REDACTED_SECRET]", redacted)
    return redacted


def compute_retention_cutoff(retention_days: int = 30, *, now: datetime | None = None) -> datetime:
    """Compute UTC timestamp cutoff for trace/artefact expiration (default 30 days)."""
    base = now or datetime.now(UTC)
    return base - timedelta(days=retention_days)


def audit_event(
    action: str,
    *,
    actor: str,
    resource_id: str,
    outcome: str = "success",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a structured security/data-lifecycle audit record."""
    logger = get_logger("dra.audit")
    record: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "action": action,
        "actor": actor,
        "resource_id": resource_id,
        "outcome": outcome,
        "details": details or {},
    }
    logger.info("audit_event", **record)
    return record


async def delete_thread_data(
    thread_id: str,
    *,
    checkpointer: Any | None = None,
    actor: str = "system",
) -> dict[str, Any]:
    """Delete checkpoints/artefacts for `thread_id` on demand and emit an audit record."""
    deleted = False
    if checkpointer is not None and hasattr(checkpointer, "adelete_thread"):
        await checkpointer.adelete_thread(thread_id)
        deleted = True
    elif checkpointer is not None and hasattr(checkpointer, "storage"):
        # MemorySaver compatibility
        storage = getattr(checkpointer, "storage", {})
        if isinstance(storage, dict) and thread_id in storage:
            del storage[thread_id]
            deleted = True
    record = audit_event(
        "delete_thread_data",
        actor=actor,
        resource_id=thread_id,
        outcome="deleted" if deleted else "not_found",
    )
    return {"thread_id": thread_id, "deleted": deleted, "audit": record}

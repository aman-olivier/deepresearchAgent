"""Tests for data privacy, PII/secret redaction, retention, and deletion (T5.4)."""

from __future__ import annotations

from datetime import UTC, datetime

from langgraph.checkpoint.memory import MemorySaver

from dra.security.privacy import (
    compute_retention_cutoff,
    delete_thread_data,
    redact_sensitive_text,
)


def test_redact_sensitive_text_and_retention() -> None:
    """Verify emails and API keys are redacted and retention cutoff matches 30 days."""
    raw = "Contact user@example.org with key sk-1234567890abcdef and tvly-abcdef123456"
    clean = redact_sensitive_text(raw)
    assert "user@example.org" not in clean
    assert "sk-1234567890abcdef" not in clean
    assert "tvly-abcdef123456" not in clean
    assert "[REDACTED_EMAIL]" in clean
    assert "[REDACTED_SECRET]" in clean

    now = datetime(2026, 12, 2, tzinfo=UTC)
    cutoff = compute_retention_cutoff(30, now=now)
    assert (now - cutoff).days == 30


async def test_delete_thread_data_removes_checkpoint_and_audits() -> None:
    """Verify on-demand thread deletion cleans MemorySaver storage and returns audit event."""
    cp = MemorySaver()
    cp.storage["thr-del-1"]["ns"] = {}  # type: ignore[index]
    res = await delete_thread_data("thr-del-1", checkpointer=cp, actor="user-1")
    assert res["deleted"] is True
    assert "thr-del-1" not in cp.storage
    assert res["audit"]["action"] == "delete_thread_data"

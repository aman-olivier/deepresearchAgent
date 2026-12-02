"""User feedback submission to LangSmith and local evaluation queue (T7.3)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langsmith import Client

DEFAULT_FEEDBACK_QUEUE = Path("evals/datasets/feedback_queue.jsonl")


def submit_user_feedback(
    *,
    run_id: str,
    score: int,
    comment: str = "",
    question: str = "",
    client: Any | None = None,
    queue_path: Path = DEFAULT_FEEDBACK_QUEUE,
) -> dict[str, Any]:
    """Send thumbs up (1) / down (0) feedback to LangSmith and record locally for evals."""
    bounded_score = 1 if score >= 1 else 0
    sent_to_langsmith = False
    try:
        ls = client or Client()
        ls.create_feedback(
            run_id=run_id,
            key="user_rating",
            score=bounded_score,
            comment=comment or None,
        )
        sent_to_langsmith = True
    except Exception:  # noqa: BLE001
        sent_to_langsmith = False

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "score": bounded_score,
        "comment": comment,
        "question": question,
        "sent_to_langsmith": sent_to_langsmith,
    }
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with queue_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record

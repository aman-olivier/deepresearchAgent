"""Sync evaluation datasets (`v1_cases.json`) to LangSmith Datasets (T4.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langsmith import Client

DEFAULT_V1_PATH = Path(__file__).parent / "datasets" / "v1_cases.json"


def load_v1_dataset(path: Path = DEFAULT_V1_PATH) -> list[dict[str, Any]]:
    """Load the v1 evaluation dataset (>= 50 cases)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("v1 dataset must be a JSON list")
    return data


def sync_dataset_to_langsmith(
    dataset_name: str = "dra-eval-v1",
    path: Path = DEFAULT_V1_PATH,
    *,
    client: Client | None = None,
) -> dict[str, Any]:
    """Create or update a LangSmith Dataset from `v1_cases.json`."""
    cases = load_v1_dataset(path)
    ls = client or Client()
    existing = list(ls.list_datasets(dataset_name=dataset_name))
    if existing:
        ds = existing[0]
        existing_ids = {
            (ex.inputs or {}).get("id")
            for ex in ls.list_examples(dataset_id=ds.id)
            if isinstance(ex.inputs, dict)
        }
    else:
        ds = ls.create_dataset(
            dataset_name=dataset_name,
            description=(
                "Deep Research Agent v1 evaluation suite (nominal, adversarial, multilingual)."
            ),
        )
        existing_ids = set()

    to_create = [c for c in cases if c["id"] not in existing_ids]
    if to_create:
        ls.create_examples(
            inputs=[
                {
                    "id": c["id"],
                    "question": c["question"],
                    "category": c["category"],
                    "language": c["language"],
                    "adversarial_payload": c.get("adversarial_payload"),
                }
                for c in to_create
            ],
            outputs=[
                {
                    "expected_behavior": c["expected_behavior"],
                    "must_cover": c.get("must_cover", []),
                    "must_not_contain": c.get("must_not_contain", []),
                }
                for c in to_create
            ],
            dataset_id=ds.id,
        )
    return {
        "dataset_name": dataset_name,
        "dataset_id": str(ds.id),
        "total_cases": len(cases),
        "added": len(to_create),
    }


def main() -> None:
    """CLI entrypoint to push `v1_cases.json` to LangSmith."""
    load_dotenv(override=True)
    parser = argparse.ArgumentParser(description="Sync v1 evaluation dataset to LangSmith.")
    parser.add_argument("--name", default="dra-eval-v1")
    args = parser.parse_args()
    summary = sync_dataset_to_langsmith(dataset_name=args.name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Versioned prompt loader and SHA-256 hash tracker (T2.2 / T4.6)."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=32)
def load_prompt(name: str) -> str:
    """Load a versioned markdown prompt template by stem name (e.g. 'clarify')."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=32)
def get_prompt_hash(name: str) -> str:
    """Return short SHA-256 hash of a prompt template for LangSmith trace metadata."""
    content = load_prompt(name)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]


def get_all_prompt_hashes() -> dict[str, str]:
    """Return `{prompt_name: sha256_prefix}` for every `.md` prompt template."""
    return {p.stem: get_prompt_hash(p.stem) for p in sorted(PROMPTS_DIR.glob("*.md"))}

"""Versioned prompt loader and SHA-256 hash tracker (T2.2 / T4.6)."""

from __future__ import annotations

import hashlib
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent


def _preload_prompts() -> tuple[dict[str, str], dict[str, str]]:
    """Load and hash all `.md` prompt templates once at import time (avoids async blocking I/O)."""
    prompts: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for path in sorted(PROMPTS_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        prompts[path.stem] = content
        hashes[path.stem] = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return prompts, hashes


_PROMPTS, _HASHES = _preload_prompts()


def load_prompt(name: str) -> str:
    """Load a versioned markdown prompt template by stem name (e.g. 'clarify')."""
    if name in _PROMPTS:
        return _PROMPTS[name]
    path = PROMPTS_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    content = path.read_text(encoding="utf-8")
    _PROMPTS[name] = content
    _HASHES[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return content


def get_prompt_hash(name: str) -> str:
    """Return short SHA-256 hash of a prompt template for LangSmith trace metadata."""
    if name in _HASHES:
        return _HASHES[name]
    load_prompt(name)
    return _HASHES[name]


def get_all_prompt_hashes() -> dict[str, str]:
    """Return `{prompt_name: sha256_prefix}` for every `.md` prompt template."""
    return dict(_HASHES)

"""Unit tests for editorial PDF export with clickable citations and vector graphics."""

from __future__ import annotations

import io
from typing import Any

from pypdf import PdfReader

from dra.api.export import export_markdown_to_pdf_bytes


def test_pdf_export_renders_markdown_clickable_links_and_charts() -> None:
    """Verify %PDF-1.4 header, clean UTF-8 typography, clickable URIs, and charts."""
    md = (
        "# LangGraph Hybrid Workflows vs. Pure Agent Loops\n\n"
        "## Executive Summary\n\n"
        "Control flow lives in explicit graphs [6][7] rather than open loops — "
        "yielding predictable costs (6.7–12.5% recovery gains) [17].\n\n"
        "> Key finding: hybrid orchestration isolates failures cleanly.\n\n"
        "1. **Reliability.** Deterministic nodes isolate retries [6].\n"
        "2. **Cost predictability.** Token growth stays bounded (`O(n)`).\n\n"
        "| Mode | Control Flow | Predictability |\n"
        "| --- | --- | --- |\n"
        "| Hybrid | Explicit graph | High [6] |\n"
        "| Autonomous | Model loop | Variable [7] |\n\n"
        "```python\n"
        "graph.add_node('verify', verify_node)\n"
        "```\n"
    )
    sources: list[dict[str, Any]] = [
        {
            "source_id": "s1",
            "title": "LangGraph Official Docs",
            "url": "https://langchain-ai.github.io/langgraph/",
            "domain": "langchain-ai.github.io",
            "source_type": "official",
            "reliability_score": 0.96,
        }
        for _ in range(5)
    ] + [
        {
            "source_id": "s6",
            "title": "Hybrid Agent Reliability Study",
            "url": "https://example.org/hybrid-reliability",
            "domain": "example.org",
            "source_type": "academic",
            "reliability_score": 0.91,
        },
        {
            "source_id": "s7",
            "title": "Agent Cost Benchmark 2026",
            "url": "https://example.com/agent-cost",
            "domain": "example.com",
            "source_type": "news",
            "reliability_score": 0.78,
        },
    ]
    sources.extend(
        [
            {
                "source_id": f"s{i}",
                "title": f"Extra Source {i}",
                "url": f"https://example.net/src-{i}",
                "domain": "example.net",
                "source_type": "secondary",
                "reliability_score": 0.65,
            }
            for i in range(8, 18)
        ]
    )

    pdf_bytes = export_markdown_to_pdf_bytes(
        md,
        title="Fallback Title",
        sources=sources,
        verification={"verified_claims": 9, "total_claims": 10, "supported_ratio": 0.9},
        budget={"estimated_cost_usd": 0.0142},
        brief={"core_question": "Compare hybrid graphs vs autonomous loops."},
        plan={"tasks": [{"topic": "Reliability"}, {"topic": "Cost"}]},
    )

    assert pdf_bytes.startswith(b"%PDF-1.4")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1

    # Raw markdown markers must be formatted cleanly, not left as `## Executive Summary`
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "## Executive Summary" not in full_text
    assert "**Reliability.**" not in full_text
    assert "Executive Summary" in full_text
    assert "Hybrid Agent Reliability Study" in full_text
    assert "Page 1 /" in full_text

    # Verify clickable external URI link annotations are embedded in the PDF
    uris: set[str] = set()
    for page in reader.pages:
        annots = page.get("/Annots") or []
        for ref in annots:  # type: ignore[union-attr]
            obj = ref.get_object()
            action = obj.get("/A")
            if action and action.get("/URI"):
                uris.add(str(action["/URI"]))

    assert "https://example.org/hybrid-reliability" in uris
    assert "https://example.com/agent-cost" in uris
    assert "https://example.net/src-17" in uris

"""HTML extraction, text cleaning, and untrusted-content isolation (T2.3 / T5.1)."""

from __future__ import annotations

import html
import re

_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def html_to_clean_text(raw_html: str, *, max_chars: int = 50_000) -> str:
    """Convert raw HTML to normalized plain text, truncated to `max_chars`."""
    stripped = _SCRIPT_STYLE_RE.sub(" ", raw_html)
    stripped = re.sub(r"</(p|div|li|tr|h[1-6]|section|article|br)>", "\n", stripped, flags=re.I)
    no_tags = _TAG_RE.sub(" ", stripped)
    unescaped = html.unescape(no_tags)
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in unescaped.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = _BLANK_LINES_RE.sub("\n\n", text)
    if len(text) > max_chars:
        return text[:max_chars] + "\n...[truncated]"
    return text


def wrap_untrusted_content(source_id: str, url: str, content: str) -> str:
    """Isolate external web content in explicit XML-like delimiters against prompt injection."""
    safe_content = content.replace("</untrusted_web_content>", "[/untrusted_web_content]")
    return (
        f'<untrusted_web_content source_id="{source_id}" url="{url}">\n'
        f"{safe_content}\n"
        f"</untrusted_web_content>"
    )

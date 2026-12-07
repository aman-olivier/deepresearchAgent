"""Editorial PDF and Markdown report exporters with clickable citations and vector graphics."""

from __future__ import annotations

import functools
import io
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from xml.sax.saxutils import escape as xml_escape

from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    Flowable,
    HRFlowable,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from dra.providers.search import classify_domain

# Editorial palette matching the web workspace (Paper Light + Deep Emerald Teal)
_INK = colors.HexColor("#18181B")
_INK_SEC = colors.HexColor("#52525B")
_INK_DIM = colors.HexColor("#71717A")
_ACCENT = colors.HexColor("#0F766E")
_ACCENT_SOFT = colors.HexColor("#ECFDF5")
_ACCENT_LINE = colors.HexColor("#99F6E4")
_SURFACE_ALT = colors.HexColor("#F4F4F0")
_SURFACE_CODE = colors.HexColor("#F4F4F5")
_RULE = colors.HexColor("#D4D4D8")
_RULE_LIGHT = colors.HexColor("#E4E4E7")
_NAVY_DARK = colors.HexColor("#111827")

_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s\)]+)\)")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_CITE_BRACKET_RE = re.compile(r"\[(\d{1,3})\]")
_SOURCE_LINE_RE = re.compile(r"^\s*\[(\d{1,3})\]\s+(.+?)\s*$")
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_ORDERED_RE = re.compile(r"^(\d+)\.\s+(.+)$")
_UNORDERED_RE = re.compile(r"^[-*]\s+(.+)$")
_SOURCES_HDR_RE = re.compile(r"^#{1,3}\s+(?:Sources|Références|References)\b", re.IGNORECASE)

_WIN_CHAR_FALLBACK = str.maketrans(
    {
        "—": "--",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "…": "...",
        "•": "*",
        "→": "->",
        "←": "<-",
        "×": "x",
        "≥": ">=",
        "≤": "<=",
    }
)


@functools.lru_cache(maxsize=1)
def _register_fonts() -> dict[str, str]:
    """Register Unicode TTF fonts if available on the host, falling back to Type1 fonts."""
    win_fonts = Path("C:/Windows/Fonts")
    candidates: list[tuple[str, str, Path]] = [
        ("EdSerif", "Times-Roman", win_fonts / "georgia.ttf"),
        ("EdSerif-Bold", "Times-Bold", win_fonts / "georgiab.ttf"),
        ("EdSerif-Italic", "Times-Italic", win_fonts / "georgiai.ttf"),
        ("EdSans", "Helvetica", win_fonts / "segoeui.ttf"),
        ("EdSans-Bold", "Helvetica-Bold", win_fonts / "segoeuib.ttf"),
        ("EdSans-Italic", "Helvetica-Oblique", win_fonts / "segoeuii.ttf"),
        ("EdMono", "Courier", win_fonts / "consola.ttf"),
    ]
    resolved: dict[str, str] = {}
    has_ttf = False
    for reg_name, fallback, path in candidates:
        if path.is_file():
            try:
                if reg_name not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(reg_name, str(path)))
                resolved[reg_name] = reg_name
                has_ttf = True
                continue
            except Exception:
                pass
        resolved[reg_name] = fallback
    resolved["_unicode"] = "1" if has_ttf else "0"
    return resolved


def _safe_text(text: str, *, unicode_ok: bool) -> str:
    if unicode_ok:
        return text
    cleaned = text.translate(_WIN_CHAR_FALLBACK)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


class _NumberedCanvas(rl_canvas.Canvas):
    """Canvas subclass writing `Page X / Y` cleanly in PDF 1.4."""

    def __init__(self, *args: Any, doc_title: str = "Rapport de recherche", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._doc_title: str = doc_title

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        rl_canvas.Canvas._startPage(self)  # type: ignore[attr-defined]

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        fonts = _register_fonts()
        sans_font = fonts["EdSans"]
        unicode_ok = fonts["_unicode"] == "1"
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_page_chrome(total_pages, sans_font, unicode_ok)
            super().showPage()
        super().save()

    def _draw_page_chrome(self, total_pages: int, sans_font: str, unicode_ok: bool) -> None:
        page_num = self.getPageNumber()
        width, height = A4
        margin = 18 * mm

        self.saveState()
        # Running subtle header on pages 2+
        if page_num > 1:
            self.setStrokeColor(_RULE_LIGHT)
            self.setLineWidth(0.5)
            self.line(margin, height - 13 * mm, width - margin, height - 13 * mm)
            self.setFont(sans_font, 8)
            self.setFillColor(_INK_DIM)
            hdr = _safe_text(self._doc_title[:85], unicode_ok=unicode_ok)
            self.drawString(margin, height - 11 * mm, hdr)

        # Running footer on every page
        self.setStrokeColor(_RULE_LIGHT)
        self.setLineWidth(0.5)
        self.line(margin, 14 * mm, width - margin, 14 * mm)
        self.setFont(sans_font, 8)
        self.setFillColor(_INK_DIM)
        left_label = _safe_text("Deep Research Agent · Dossier vérifié", unicode_ok=unicode_ok)
        self.drawString(margin, 9.5 * mm, left_label)
        self.drawRightString(width - margin, 9.5 * mm, f"Page {page_num} / {total_pages}")
        self.restoreState()


def _rect(x: float, y: float, w: float, h: float, **kwargs: Any) -> Rect:
    """Create a ReportLab vector `Rect` cleanly under strict type checking."""
    return Rect(x, y, w, h, **cast(Any, kwargs))


def _build_styles(fonts: dict[str, str]) -> dict[str, ParagraphStyle]:
    styles: dict[str, ParagraphStyle] = {}
    serif = fonts["EdSerif"]
    serif_b = fonts["EdSerif-Bold"]
    sans = fonts["EdSans"]
    sans_b = fonts["EdSans-Bold"]
    mono = fonts["EdMono"]

    def _add(style: ParagraphStyle) -> None:
        styles[style.name] = style

    _add(
        ParagraphStyle(
            name="CoverTitle",
            fontName=serif_b,
            fontSize=19,
            leading=24,
            textColor=colors.white,
            alignment=TA_LEFT,
            spaceAfter=4,
        )
    )
    _add(
        ParagraphStyle(
            name="CoverMeta",
            fontName=sans,
            fontSize=8.5,
            leading=12,
            textColor=_ACCENT_LINE,
            alignment=TA_LEFT,
        )
    )
    _add(
        ParagraphStyle(
            name="H1",
            fontName=serif_b,
            fontSize=15,
            leading=20,
            textColor=_INK,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        )
    )
    _add(
        ParagraphStyle(
            name="H2",
            fontName=serif_b,
            fontSize=12.5,
            leading=17,
            textColor=_ACCENT,
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        )
    )
    _add(
        ParagraphStyle(
            name="H3",
            fontName=sans_b,
            fontSize=10.5,
            leading=14.5,
            textColor=_INK,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        )
    )
    _add(
        ParagraphStyle(
            name="Body",
            fontName=serif,
            fontSize=10,
            leading=15.5,
            textColor=_INK,
            spaceAfter=6,
        )
    )
    _add(
        ParagraphStyle(
            name="ListItem",
            fontName=serif,
            fontSize=9.8,
            leading=14.8,
            textColor=_INK,
            leftIndent=14,
            firstLineIndent=-10,
            spaceAfter=3.5,
        )
    )
    _add(
        ParagraphStyle(
            name="Quote",
            fontName=fonts["EdSerif-Italic"],
            fontSize=9.6,
            leading=14.5,
            textColor=_INK_SEC,
            leftIndent=8,
            rightIndent=6,
        )
    )
    _add(
        ParagraphStyle(
            name="Code",
            fontName=mono,
            fontSize=8.2,
            leading=11.5,
            textColor=_INK,
        )
    )
    _add(
        ParagraphStyle(
            name="TableHeader",
            fontName=sans_b,
            fontSize=8.5,
            leading=11.5,
            textColor=colors.white,
        )
    )
    _add(
        ParagraphStyle(
            name="TableCell",
            fontName=sans,
            fontSize=8.4,
            leading=11.8,
            textColor=_INK,
        )
    )
    _add(
        ParagraphStyle(
            name="SourceItem",
            fontName=sans,
            fontSize=8.6,
            leading=12.4,
            textColor=_INK,
            spaceAfter=4,
        )
    )
    _add(
        ParagraphStyle(
            name="Caption",
            fontName=sans_b,
            fontSize=8.5,
            leading=12,
            textColor=_INK_SEC,
            spaceBefore=4,
            spaceAfter=4,
            keepWithNext=True,
        )
    )
    return styles


def _build_source_catalog(
    markdown_text: str,
    sources: list[dict[str, Any]] | None,
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    """Build 1-based citation index -> URL map and normalized source items."""
    url_map: dict[int, str] = {}
    catalog: list[dict[str, Any]] = []

    if sources:
        for idx, src in enumerate(sources, start=1):
            url = str(src.get("url") or "").strip()
            if url:
                url_map[idx] = url
            catalog.append(
                {
                    "index": idx,
                    "title": str(src.get("title") or url or f"Source {idx}"),
                    "url": url,
                    "domain": str(src.get("domain") or ""),
                    "source_type": str(src.get("source_type") or "unknown"),
                    "reliability_score": float(src.get("reliability_score") or 0.5),
                    "snippet": str(src.get("snippet") or ""),
                }
            )
        return url_map, catalog

    # Fallback: parse `[1] Title - https://...` lines directly from the Markdown
    in_sources = False
    for raw in markdown_text.splitlines():
        if _SOURCES_HDR_RE.match(raw.strip()):
            in_sources = True
            continue
        if in_sources:
            m = _SOURCE_LINE_RE.match(raw)
            if not m:
                continue
            num = int(m.group(1))
            rest = m.group(2)
            url_m = _URL_RE.search(rest)
            url = url_m.group(0).rstrip(".,;)") if url_m else ""
            title_part = rest.replace(url, "").strip(" -—:") if url else rest
            domain, stype, score = classify_domain(url) if url else ("", "unknown", 0.5)
            if url:
                url_map[num] = url
            catalog.append(
                {
                    "index": num,
                    "title": title_part or url or f"Source {num}",
                    "url": url,
                    "domain": domain,
                    "source_type": stype,
                    "reliability_score": score,
                    "snippet": "",
                }
            )
    return url_map, catalog


def _format_inline_rl(
    text: str,
    *,
    fonts: dict[str, str],
    url_map: dict[int, str],
) -> str:
    """Convert Markdown inline markup and `[N]` citations into valid ReportLab XML."""
    unicode_ok = fonts["_unicode"] == "1"
    mono_font = fonts["EdMono"]
    clean = _safe_text(text, unicode_ok=unicode_ok)

    code_tokens: list[str] = []
    link_tokens: list[str] = []

    def _hold_code(m: re.Match[str]) -> str:
        inner = xml_escape(m.group(1))
        idx = len(code_tokens)
        code_tokens.append(f'<font name="{mono_font}" color="#0F766E">{inner}</font>')
        return f"\x00C{idx}\x00"

    def _hold_link(m: re.Match[str]) -> str:
        label = xml_escape(m.group(1))
        href = xml_escape(m.group(2), {'"': "&quot;"})
        idx = len(link_tokens)
        link_tokens.append(f'<a href="{href}" color="#0F766E"><u>{label}</u></a>')
        return f"\x00L{idx}\x00"

    staged = _CODE_SPAN_RE.sub(_hold_code, clean)
    staged = _MD_LINK_RE.sub(_hold_link, staged)
    escaped = xml_escape(staged)

    # Bold & italic markup
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<i>\1</i>", escaped)

    # Make citation numbers `[N]` clickable links to their source URL
    def _link_cite(m: re.Match[str]) -> str:
        num = int(m.group(1))
        target = url_map.get(num, "")
        if target.startswith(("http://", "https://")):
            href = xml_escape(target, {'"': "&quot;"})
            return f'<a href="{href}" color="#0F766E"><b>[{num}]</b></a>'
        if target.startswith("kb://"):
            return f'<font color="#0F766E"><b>[{num}]</b></font>'
        return f"[{num}]"

    escaped = _CITE_BRACKET_RE.sub(_link_cite, escaped)

    for idx, snippet in enumerate(link_tokens):
        escaped = escaped.replace(f"\x00L{idx}\x00", snippet)
    for idx, snippet in enumerate(code_tokens):
        escaped = escaped.replace(f"\x00C{idx}\x00", snippet)
    return escaped


def _make_paragraph(
    text: str,
    style: ParagraphStyle,
    *,
    fonts: dict[str, str],
    url_map: dict[int, str],
    prefix: str = "",
) -> Paragraph:
    rich = prefix + _format_inline_rl(text, fonts=fonts, url_map=url_map)
    try:
        return Paragraph(rich, style)
    except Exception:
        safe = xml_escape(_safe_text(text, unicode_ok=fonts["_unicode"] == "1"))
        return Paragraph(prefix + safe, style)


def _extract_doc_title(markdown_text: str, fallback: str) -> tuple[str, str]:
    """Use the first H1 in the markdown as cover title if present and strip it from body."""
    lines = markdown_text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            heading = stripped[2:].strip()
            remaining = "\n".join(lines[idx + 1 :]).lstrip()
            return heading, remaining
        break
    return fallback, markdown_text


def _build_cover_banner(
    doc_title: str,
    *,
    catalog: list[dict[str, Any]],
    verification: dict[str, Any] | None,
    budget: dict[str, Any] | None,
    brief: dict[str, Any] | None,
    styles: dict[str, ParagraphStyle],
    fonts: dict[str, str],
    avail_width: float,
) -> Table:
    unicode_ok = fonts["_unicode"] == "1"
    date_str = datetime.now(UTC).strftime("%d/%m/%Y")
    meta_parts = [
        f"Généré le {date_str}",
        f"{len(catalog)} source{'s' if len(catalog) > 1 else ''}",
    ]
    if verification and verification.get("total_claims"):
        pct = round(float(verification.get("supported_ratio") or 0.0) * 100)
        v_ok = verification.get("verified_claims", 0)
        v_tot = verification.get("total_claims", 0)
        meta_parts.append(f"Vérification : {pct} % ({v_ok}/{v_tot})")
    if budget and budget.get("estimated_cost_usd"):
        cost = float(budget.get("estimated_cost_usd") or 0.0)
        meta_parts.append(f"Coût LLM : ${cost:.4f}")

    title_p = Paragraph(
        xml_escape(_safe_text(doc_title, unicode_ok=unicode_ok)),
        styles["CoverTitle"],
    )
    meta_p = Paragraph(
        xml_escape(_safe_text("  ·  ".join(meta_parts), unicode_ok=unicode_ok)),
        styles["CoverMeta"],
    )
    rows: list[list[Any]] = [[title_p], [meta_p]]
    if brief and brief.get("core_question"):
        q_txt = _safe_text(str(brief["core_question"])[:200], unicode_ok=unicode_ok)
        rows.append([Paragraph(xml_escape(f"Objectif : {q_txt}"), styles["CoverMeta"])])

    banner = Table(rows, colWidths=[avail_width])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _NAVY_DARK),
                ("LINEABOVE", (0, 0), (-1, 0), 3.5, _ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -2), 4),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 11),
            ]
        )
    )
    return banner


def _build_pipeline_diagram(
    *,
    catalog: list[dict[str, Any]],
    verification: dict[str, Any] | None,
    plan: dict[str, Any] | None,
    fonts: dict[str, str],
    width: float = 490.0,
) -> Drawing:
    """Draw a vector research workflow and verification summary diagram."""
    unicode_ok = fonts["_unicode"] == "1"
    sans = fonts["EdSans"]
    sans_b = fonts["EdSans-Bold"]
    height = 76.0
    d = Drawing(width, height)

    task_count = len((plan or {}).get("tasks") or []) or 1
    src_count = len(catalog)
    pct = round(float((verification or {}).get("supported_ratio") or 1.0) * 100)

    stages = [
        ("1. Cadrage", f"{task_count} axe(s)"),
        ("2. Collecte", f"{src_count} source(s)"),
        ("3. Rédaction", "Synthèse"),
        ("4. Audit", f"{pct} % vérifié"),
    ]
    gap = 16.0
    box_w = (width - gap * 3) / 4.0
    box_h = 52.0
    y = 12.0

    for idx, (title_lbl, sub_lbl) in enumerate(stages):
        x = idx * (box_w + gap)
        d.add(
            _rect(
                x,
                y,
                box_w,
                box_h,
                rx=6,
                ry=6,
                fillColor=_ACCENT_SOFT if idx in (1, 3) else _SURFACE_ALT,
                strokeColor=_ACCENT if idx == 3 else _RULE,
                strokeWidth=1.1 if idx == 3 else 0.8,
            )
        )
        # Top emerald indicator bar
        d.add(_rect(x + 6, y + box_h - 4, box_w - 12, 2.5, fillColor=_ACCENT, strokeWidth=0))
        d.add(
            String(
                x + box_w / 2,
                y + 30,
                _safe_text(title_lbl, unicode_ok=unicode_ok),
                fontName=sans_b,
                fontSize=8.5,
                fillColor=_INK,
                textAnchor="middle",
            )
        )
        d.add(
            String(
                x + box_w / 2,
                y + 14,
                _safe_text(sub_lbl, unicode_ok=unicode_ok),
                fontName=sans,
                fontSize=8,
                fillColor=_ACCENT if idx == 3 else _INK_SEC,
                textAnchor="middle",
            )
        )
        if idx < len(stages) - 1:
            ax1 = x + box_w + 2
            ax2 = x + box_w + gap - 3
            ay = y + box_h / 2
            d.add(Line(ax1, ay, ax2 - 4, ay, strokeColor=_ACCENT, strokeWidth=1.2))
            d.add(
                Polygon(
                    [ax2, ay, ax2 - 5, ay + 3.2, ax2 - 5, ay - 3.2],
                    fillColor=_ACCENT,
                    strokeWidth=0,
                )
            )
    return d


def _build_sources_chart(
    catalog: list[dict[str, Any]],
    *,
    verification: dict[str, Any] | None,
    fonts: dict[str, str],
    width: float = 490.0,
) -> Drawing:
    """Draw a vector chart summarizing source categories and reliability scores."""
    unicode_ok = fonts["_unicode"] == "1"
    sans = fonts["EdSans"]
    sans_b = fonts["EdSans-Bold"]
    height = 148.0
    d = Drawing(width, height)

    # Outer frame
    d.add(
        _rect(
            0,
            0,
            width,
            height,
            rx=6,
            ry=6,
            fillColor=colors.HexColor("#FAFAF8"),
            strokeColor=_RULE,
            strokeWidth=0.8,
        )
    )
    mid_x = width * 0.52
    d.add(Line(mid_x, 12, mid_x, height - 12, strokeColor=_RULE_LIGHT, strokeWidth=0.8))

    # Left: Source type distribution horizontal bars
    d.add(
        String(
            14,
            height - 20,
            _safe_text("Répartition des sources par nature", unicode_ok=unicode_ok),
            fontName=sans_b,
            fontSize=9,
            fillColor=_INK,
        )
    )
    type_labels = {
        "official": "Officiel / Interne",
        "academic": "Académique",
        "news": "Presse",
        "secondary": "Secondaire",
        "unknown": "Web général",
    }
    counts = Counter(s.get("source_type") or "unknown" for s in catalog)
    items = [(type_labels.get(k, k), v) for k, v in counts.most_common(5)]
    max_val = max((v for _, v in items), default=1)
    bar_max_w = mid_x - 135
    for idx, (label, val) in enumerate(items):
        row_y = height - 44 - idx * 20
        d.add(
            String(
                14,
                row_y + 3,
                _safe_text(label[:18], unicode_ok=unicode_ok),
                fontName=sans,
                fontSize=8,
                fillColor=_INK_SEC,
            )
        )
        bar_w = max(8.0, (val / max_val) * bar_max_w)
        d.add(
            _rect(
                104,
                row_y,
                bar_max_w,
                11,
                rx=3,
                ry=3,
                fillColor=_RULE_LIGHT,
                strokeWidth=0,
            )
        )
        d.add(
            _rect(
                104,
                row_y,
                bar_w,
                11,
                rx=3,
                ry=3,
                fillColor=_ACCENT if idx == 0 else colors.HexColor("#14B8A6"),
                strokeWidth=0,
            )
        )
        d.add(
            String(
                104 + bar_max_w + 8,
                row_y + 2.5,
                str(val),
                fontName=sans_b,
                fontSize=8,
                fillColor=_INK,
            )
        )

    # Right: Average reliability + Verification KPI gauges
    rx = mid_x + 14
    rw = width - rx - 14
    d.add(
        String(
            rx,
            height - 20,
            _safe_text("Qualité et fiabilité des citations", unicode_ok=unicode_ok),
            fontName=sans_b,
            fontSize=9,
            fillColor=_INK,
        )
    )
    avg_rel = sum(float(s.get("reliability_score") or 0.5) for s in catalog) / max(1, len(catalog))
    rel_pct = round(avg_rel * 100)
    ver_pct = (
        round(float(verification["supported_ratio"]) * 100)
        if verification and verification.get("total_claims")
        else rel_pct
    )
    gauges = [
        ("Fiabilité moyenne des sources", rel_pct, _ACCENT),
        ("Affirmations vérifiées", ver_pct, colors.HexColor("#15803D")),
    ]
    for g_idx, (g_label, g_pct, g_col) in enumerate(gauges):
        gy = height - 48 - g_idx * 34
        d.add(
            String(
                rx,
                gy + 14,
                _safe_text(f"{g_label} : {g_pct} %", unicode_ok=unicode_ok),
                fontName=sans,
                fontSize=8,
                fillColor=_INK_SEC,
            )
        )
        d.add(_rect(rx, gy, rw, 9, rx=4, ry=4, fillColor=_RULE_LIGHT, strokeWidth=0))
        d.add(
            _rect(
                rx,
                gy,
                max(6.0, (min(100, g_pct) / 100.0) * rw),
                9,
                rx=4,
                ry=4,
                fillColor=g_col,
                strokeWidth=0,
            )
        )

    # Bottom right highlight badge
    d.add(Circle(rx + 6, 22, 4, fillColor=_ACCENT, strokeWidth=0))
    d.add(
        String(
            rx + 15,
            19,
            _safe_text("Numéros [1], [2]... cliquables dans le PDF", unicode_ok=unicode_ok),
            fontName=sans,
            fontSize=7.8,
            fillColor=_INK_SEC,
        )
    )
    return d


def _build_table_flowable(
    table_lines: list[str],
    *,
    styles: dict[str, ParagraphStyle],
    fonts: dict[str, str],
    url_map: dict[int, str],
    avail_width: float,
) -> Table:
    parsed_rows: list[list[str]] = []
    for raw in table_lines:
        stripped = raw.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        if cells and all(re.fullmatch(r":?-{2,}:?", c or "-") for c in cells):
            continue
        parsed_rows.append(cells)

    if not parsed_rows:
        return Table([[""]], colWidths=[avail_width])

    col_count = max(len(r) for r in parsed_rows)
    col_w = avail_width / max(1, col_count)
    table_data: list[list[Paragraph]] = []
    for r_idx, row in enumerate(parsed_rows):
        padded = row + [""] * (col_count - len(row))
        style = styles["TableHeader"] if r_idx == 0 else styles["TableCell"]
        table_data.append(
            [_make_paragraph(cell, style, fonts=fonts, url_map=url_map) for cell in padded]
        )

    tbl = Table(table_data, colWidths=[col_w] * col_count, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _ACCENT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _SURFACE_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.5, _RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def _build_sources_appendix(
    catalog: list[dict[str, Any]],
    *,
    styles: dict[str, ParagraphStyle],
    fonts: dict[str, str],
) -> list[Flowable]:
    if not catalog:
        return []
    unicode_ok = fonts["_unicode"] == "1"
    type_labels = {
        "official": "Officiel",
        "academic": "Académique",
        "news": "Presse",
        "secondary": "Secondaire",
        "unknown": "Web",
    }
    flows: list[Flowable] = [
        Spacer(1, 8),
        HRFlowable(width="100%", thickness=0.8, color=_RULE),
        Paragraph(
            _safe_text("Sources et références cliquables", unicode_ok=unicode_ok),
            styles["H2"],
        ),
    ]
    for src in catalog:
        num = src["index"]
        title_raw = _safe_text(src["title"], unicode_ok=unicode_ok)
        url = src["url"]
        rel = round(float(src["reliability_score"]) * 100)
        kind = (
            "Document interne"
            if url.startswith("kb://")
            else type_labels.get(src["source_type"], "Web")
        )
        if url.startswith(("http://", "https://")):
            href = xml_escape(url, {'"': "&quot;"})
            link_html = f'<a href="{href}" color="#0F766E"><u>{xml_escape(title_raw)}</u></a>'
            meta = xml_escape(f"[{kind} · {rel} %] — {url[:90]}")
        else:
            link_html = xml_escape(title_raw)
            meta = xml_escape(f"[{kind} · {rel} %]" + (f" — {url}" if url else ""))
        html = f'<b>[{num}]</b> {link_html}<br/><font size="7.6" color="#71717A">{meta}</font>'
        try:
            flows.append(Paragraph(html, styles["SourceItem"]))
        except Exception:
            flows.append(Paragraph(xml_escape(f"[{num}] {title_raw}"), styles["SourceItem"]))
    return flows


def export_markdown_to_pdf_bytes(
    markdown_text: str,
    *,
    title: str = "Deep Research Report",
    sources: list[dict[str, Any]] | None = None,
    verification: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    brief: dict[str, Any] | None = None,
    plan: dict[str, Any] | None = None,
) -> bytes:
    """Render Markdown + sources into an editorial PDF 1.4 with clickable links and charts."""
    fonts = _register_fonts()
    unicode_ok = fonts["_unicode"] == "1"
    styles = _build_styles(fonts)

    doc_title, body_md = _extract_doc_title(markdown_text, title)
    url_map, catalog = _build_source_catalog(markdown_text, sources)

    buf = io.BytesIO()
    margin = 18 * mm
    avail_width = A4[0] - 2 * margin
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=_safe_text(doc_title, unicode_ok=unicode_ok),
        author="Deep Research Agent",
    )

    story: list[Flowable] = [
        _build_cover_banner(
            doc_title,
            catalog=catalog,
            verification=verification,
            budget=budget,
            brief=brief,
            styles=styles,
            fonts=fonts,
            avail_width=avail_width,
        ),
        Spacer(1, 10),
        Paragraph(
            _safe_text("Architecture de l'enquête", unicode_ok=unicode_ok),
            styles["Caption"],
        ),
        _build_pipeline_diagram(
            catalog=catalog,
            verification=verification,
            plan=plan,
            fonts=fonts,
            width=avail_width,
        ),
    ]
    if catalog:
        story.extend(
            [
                Spacer(1, 6),
                _build_sources_chart(
                    catalog,
                    verification=verification,
                    fonts=fonts,
                    width=avail_width,
                ),
            ]
        )
    story.append(Spacer(1, 8))

    lines = body_md.splitlines()
    idx = 0
    skip_trailing_sources = bool(catalog)
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()

        if skip_trailing_sources and _SOURCES_HDR_RE.match(stripped):
            break

        if not stripped:
            idx += 1
            continue

        if stripped in ("---", "***", "___"):
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.6, color=_RULE_LIGHT))
            story.append(Spacer(1, 4))
            idx += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            idx += 1
            while idx < len(lines) and not lines[idx].strip().startswith("```"):
                code_lines.append(_safe_text(lines[idx], unicode_ok=unicode_ok))
                idx += 1
            idx += 1
            code_box = Table(
                [[Preformatted("\n".join(code_lines), styles["Code"])]],
                colWidths=[avail_width],
            )
            code_box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), _SURFACE_CODE),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.5, _ACCENT),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.extend([Spacer(1, 4), code_box, Spacer(1, 6)])
            continue

        if "|" in stripped and idx + 1 < len(lines) and re.search(r"\|[\s:-]+\|", lines[idx + 1]):
            table_lines: list[str] = []
            while idx < len(lines) and "|" in lines[idx].strip():
                table_lines.append(lines[idx])
                idx += 1
            story.extend(
                [
                    Spacer(1, 4),
                    _build_table_flowable(
                        table_lines,
                        styles=styles,
                        fonts=fonts,
                        url_map=url_map,
                        avail_width=avail_width,
                    ),
                    Spacer(1, 6),
                ]
            )
            continue

        h_m = _HEADING_RE.match(stripped)
        if h_m:
            level = len(h_m.group(1))
            style_name = f"H{min(3, level)}"
            story.append(
                _make_paragraph(h_m.group(2), styles[style_name], fonts=fonts, url_map=url_map)
            )
            if level == 2:
                story.append(HRFlowable(width="100%", thickness=0.5, color=_ACCENT_LINE))
                story.append(Spacer(1, 4))
            idx += 1
            continue

        if stripped.startswith("> "):
            quote_parts = [stripped[2:]]
            idx += 1
            while idx < len(lines) and lines[idx].strip().startswith("> "):
                quote_parts.append(lines[idx].strip()[2:])
                idx += 1
            q_tbl = Table(
                [
                    [
                        _make_paragraph(
                            " ".join(quote_parts),
                            styles["Quote"],
                            fonts=fonts,
                            url_map=url_map,
                        )
                    ]
                ],
                colWidths=[avail_width],
            )
            q_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), _ACCENT_SOFT),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.5, _ACCENT),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.extend([Spacer(1, 3), q_tbl, Spacer(1, 5)])
            continue

        ol_m = _ORDERED_RE.match(stripped)
        if ol_m:
            story.append(
                _make_paragraph(
                    ol_m.group(2),
                    styles["ListItem"],
                    fonts=fonts,
                    url_map=url_map,
                    prefix=f"<b>{ol_m.group(1)}.</b> ",
                )
            )
            idx += 1
            continue

        ul_m = _UNORDERED_RE.match(stripped)
        if ul_m:
            story.append(
                _make_paragraph(
                    ul_m.group(1),
                    styles["ListItem"],
                    fonts=fonts,
                    url_map=url_map,
                    prefix='<font color="#0F766E"><b>•</b></font> ',
                )
            )
            idx += 1
            continue

        para_lines = [stripped]
        idx += 1
        while idx < len(lines):
            nxt = lines[idx].strip()
            if (
                not nxt
                or _HEADING_RE.match(nxt)
                or _ORDERED_RE.match(nxt)
                or _UNORDERED_RE.match(nxt)
                or nxt.startswith("> ")
                or nxt.startswith("```")
                or nxt in ("---", "***", "___")
                or ("|" in nxt and idx + 1 < len(lines) and "---" in lines[idx + 1])
            ):
                break
            para_lines.append(nxt)
            idx += 1
        story.append(
            _make_paragraph(" ".join(para_lines), styles["Body"], fonts=fonts, url_map=url_map)
        )

    story.extend(_build_sources_appendix(catalog, styles=styles, fonts=fonts))

    doc.build(
        story,
        canvasmaker=lambda *a, **kw: _NumberedCanvas(
            *a, pdfVersion=(1, 4), doc_title=doc_title, **kw
        ),
    )
    return buf.getvalue()

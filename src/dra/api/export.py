"""Markdown and lightweight PDF report exporters (T7.2)."""

from __future__ import annotations

import textwrap


def _escape_pdf_text(text: str) -> str:
    latin = text.encode("latin-1", errors="replace").decode("latin-1")
    return latin.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def export_markdown_to_pdf_bytes(
    markdown_text: str, *, title: str = "Deep Research Report"
) -> bytes:
    """Render Markdown text into a valid multi-page PDF 1.4 document without heavy C deps."""
    raw_lines = [title, "=" * min(len(title), 60), ""]
    for raw in markdown_text.splitlines():
        wrapped = textwrap.wrap(raw, width=90) if raw.strip() else [""]
        raw_lines.extend(wrapped)

    lines_per_page = 46
    pages_lines = [
        raw_lines[i : i + lines_per_page] for i in range(0, max(1, len(raw_lines)), lines_per_page)
    ]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_obj_ids = [4 + idx * 2 for idx in range(len(pages_lines))]
    kids_ref = " ".join(f"{pid} 0 R" for pid in page_obj_ids)

    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    pages_obj = (
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(page_obj_ids)} >>\nendobj\n"
    )
    objects.append(pages_obj.encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for idx, page_lines in enumerate(pages_lines):
        page_id = 4 + idx * 2
        content_id = page_id + 1
        stream_cmds = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
        for line in page_lines:
            stream_cmds.append(f"({_escape_pdf_text(line)}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")

        objects.append(
            (
                f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n"
            ).encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n").encode(
            "ascii"
        )
    )
    return bytes(out)

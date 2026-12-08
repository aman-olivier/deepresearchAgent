"""Local CPU-friendly enterprise knowledge base with zones and FTS5 PrivateRetriever."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
import sqlite3
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

from dra.providers.search import PrivateRetriever, SearchResult, make_source_id

ALLOWED_KB_EXTENSIONS = frozenset({".txt", ".md", ".csv", ".json", ".pdf"})
_ZONE_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_QUERY_STOPWORDS = frozenset(
    {
        # French stopwords & meta-words
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",
        "de",
        "d",
        "et",
        "ou",
        "en",
        "dans",
        "sur",
        "pour",
        "par",
        "avec",
        "sans",
        "est",
        "sont",
        "ce",
        "cet",
        "cette",
        "ces",
        "qui",
        "que",
        "quoi",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "dont",
        "comment",
        "moi",
        "nous",
        "vous",
        "il",
        "elle",
        "on",
        "se",
        "mon",
        "ma",
        "mes",
        "nos",
        "vos",
        "document",
        "documents",
        "fichier",
        "fichiers",
        "pdf",
        "texte",
        "contenu",
        "page",
        "resumer",
        "resume",
        "resumes",
        "synthese",
        "synthetiser",
        "analyser",
        "analyse",
        "parle",
        "parlent",
        "sujet",
        "informations",
        "information",
        "trouver",
        "chercher",
        "donner",
        "donne",
        "dire",
        "dit",
        "expliquer",
        "explique",
        "base",
        "interne",
        # English / Italian / Spanish common words
        "the",
        "and",
        "for",
        "with",
        "from",
        "this",
        "that",
        "what",
        "about",
        "which",
        "summarize",
        "summary",
        "overview",
        "explain",
        "file",
        "files",
        "read",
        "lo",
        "gli",
        "una",
        "del",
        "della",
        "che",
        "come",
        "cosa",
        "con",
        "per",
    }
)
_OVERVIEW_TERMS = frozenset(
    {
        "resume",
        "resumer",
        "resumes",
        "synthese",
        "synthetiser",
        "apercu",
        "sommaire",
        "presentation",
        "presenter",
        "contenu",
        "theme",
        "themes",
        "sujet",
        "global",
        "general",
        "summary",
        "summarize",
        "overview",
        "tldr",
    }
)


def normalize_zone(zone: str | None) -> str:
    """Normalize a zone/compartment identifier into a safe lowercase slug."""
    raw = (zone or "").strip().lower()
    if not raw:
        return "general"
    ascii_raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
    slug = _ZONE_CLEAN_RE.sub("-", ascii_raw).strip("-_")
    return slug[:40] or "general"


def extract_text_sections(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Extract `(page_num, text)` sections from supported enterprise file bytes."""
    clean_name = Path(filename).name
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_KB_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_KB_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Allowed formats: {supported}")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        sections: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append((idx, text))
        if not sections:
            raise ValueError(
                "No selectable text found in PDF (scanned PDFs require OCR before indexing)."
            )
        return sections

    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Uploaded file contains no readable text.")
    if ext == ".json":
        try:
            parsed = json.loads(text)
            text = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return [(None, text)]


def chunk_text(text: str, *, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    """Split text cleanly into overlapping character chunks."""
    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking near whitespace/newline when possible
            split_at = max(cleaned.rfind("\n", start, end), cleaned.rfind(" ", start, end))
            if split_at > start + chunk_size // 2:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _strip_accents(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def is_overview_query(query: str) -> bool:
    """Return True when a query asks for a summary/overview rather than specific keywords."""
    tokens = [_strip_accents(t) for t in _WORD_RE.findall(query.lower())]
    meaningful = [t for t in tokens if len(t) >= 2 and t not in _QUERY_STOPWORDS]
    if any(t in _OVERVIEW_TERMS for t in tokens) and len(meaningful) <= 3:
        return True
    return len(meaningful) == 0


def _build_fts_query(query: str) -> str:
    tokens = _WORD_RE.findall(query.lower())
    filtered = [t for t in tokens if len(t) >= 2 and _strip_accents(t) not in _QUERY_STOPWORDS] or [
        t for t in tokens if len(t) >= 2
    ]
    unique = list(dict.fromkeys(filtered))[:12]
    if not unique:
        return ""
    return " OR ".join(f'"{tok}"' for tok in unique)


class EnterpriseKnowledgeBase(PrivateRetriever):
    """Zero-VRAM SQLite FTS5 knowledge base supporting zone isolation and PrivateRetriever."""

    def __init__(self, db_path: Path | str = ".dra_cache/knowledge_base.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    doc_id TEXT PRIMARY KEY,
                    zone TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    owner_id TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kb_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    page_num INTEGER,
                    content TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
                    content,
                    filename,
                    zone,
                    content='kb_chunks',
                    content_rowid='chunk_id',
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TRIGGER IF NOT EXISTS kb_chunks_ai AFTER INSERT ON kb_chunks BEGIN
                    INSERT INTO kb_chunks_fts(rowid, content, filename, zone)
                    VALUES (new.chunk_id, new.content, new.filename, new.zone);
                END;

                CREATE TRIGGER IF NOT EXISTS kb_chunks_ad AFTER DELETE ON kb_chunks BEGIN
                    INSERT INTO kb_chunks_fts(kb_chunks_fts, rowid, content, filename, zone)
                    VALUES ('delete', old.chunk_id, old.content, old.filename, old.zone);
                END;
                """
            )
            self._conn.commit()

    def ingest_file(
        self,
        filename: str,
        data: bytes,
        *,
        zone: str = "general",
        owner_id: str = "anonymous-dev",
        content_type: str = "",
        max_bytes: int = 10_000_000,
    ) -> dict[str, Any]:
        """Extract, chunk, and index an uploaded file into the specified zone."""
        clean_name = Path(filename).name.strip()
        if not clean_name:
            raise ValueError("Missing filename")
        if len(data) == 0:
            raise ValueError("Uploaded file is empty")
        if len(data) > max_bytes:
            raise ValueError(f"File exceeds maximum allowed size ({max_bytes // 1_000_000} MB)")

        norm_zone = normalize_zone(zone)
        sections = extract_text_sections(clean_name, data)
        chunk_rows: list[tuple[int | None, str]] = []
        for page_num, sec_text in sections:
            for piece in chunk_text(sec_text):
                chunk_rows.append((page_num, piece))
        if not chunk_rows:
            raise ValueError("No indexable text chunks extracted from file.")

        digest = hashlib.sha256(f"{owner_id}:{norm_zone}:{clean_name}".encode()).hexdigest()[:12]
        doc_id = f"doc-{digest}"
        now = time.time()
        inferred_type = content_type or Path(clean_name).suffix.lower().lstrip(".") or "text"

        with self._lock:
            # Replace prior version with same owner/zone/filename cleanly
            self._conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM kb_documents WHERE doc_id = ?", (doc_id,))
            self._conn.execute(
                """
                INSERT INTO kb_documents (
                    doc_id, zone, filename, content_type, size_bytes,
                    chunk_count, owner_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    norm_zone,
                    clean_name,
                    inferred_type,
                    len(data),
                    len(chunk_rows),
                    owner_id,
                    now,
                ),
            )
            self._conn.executemany(
                """
                INSERT INTO kb_chunks (doc_id, zone, filename, page_num, content)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(doc_id, norm_zone, clean_name, page_num, text) for page_num, text in chunk_rows],
            )
            self._conn.commit()

        return {
            "doc_id": doc_id,
            "zone": norm_zone,
            "filename": clean_name,
            "content_type": inferred_type,
            "size_bytes": len(data),
            "chunk_count": len(chunk_rows),
            "owner_id": owner_id,
            "created_at": now,
        }

    def list_documents(
        self,
        *,
        zone: str | None = None,
        owner_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List indexed documents optionally filtered by zone and owner."""
        clauses: list[str] = []
        params: list[Any] = []
        if zone:
            clauses.append("zone = ?")
            params.append(normalize_zone(zone))
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(owner_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT doc_id, zone, filename, content_type,
                   size_bytes, chunk_count, owner_id, created_at
            FROM kb_documents
            {where}
            ORDER BY created_at DESC
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def list_zones(self, *, owner_id: str | None = None) -> list[dict[str, Any]]:
        """List distinct zones and their document counts."""
        where = "WHERE owner_id = ?" if owner_id is not None else ""
        params = [owner_id] if owner_id is not None else []
        sql = f"""
            SELECT zone, COUNT(*) AS doc_count, COALESCE(SUM(chunk_count), 0) AS chunk_count
            FROM kb_documents
            {where}
            GROUP BY zone
            ORDER BY zone ASC
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str, *, owner_id: str | None = None) -> bool:
        """Delete a document and its indexed chunks, enforcing owner when provided."""
        with self._lock:
            if owner_id is not None:
                row = self._conn.execute(
                    "SELECT doc_id FROM kb_documents WHERE doc_id = ? AND owner_id = ?",
                    (doc_id, owner_id),
                ).fetchone()
                if row is None:
                    return False
            cur = self._conn.execute("DELETE FROM kb_documents WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _rows_to_results(rows: list[sqlite3.Row]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for idx, row in enumerate(rows):
            doc_id = str(row["doc_id"])
            zone = str(row["zone"])
            filename = str(row["filename"])
            page_num = row["page_num"]
            chunk_id = int(row["chunk_id"])
            loc = f"p{page_num}" if page_num is not None else f"c{chunk_id}"
            url = f"kb://{zone}/{doc_id}/{loc}"
            page_label = f", p.{page_num}" if page_num is not None else ""
            results.append(
                SearchResult(
                    source_id=make_source_id(url),
                    url=url,
                    title=f"{filename} (zone: {zone}{page_label})",
                    snippet=str(row["content"])[:1500],
                    score=round(max(0.55, min(0.99, 0.96 - idx * 0.04)), 3),
                    source_type="official",
                )
            )
        return results

    @staticmethod
    def _scope_filters(
        zones: list[str] | None,
        owner_id: str | None,
    ) -> tuple[str, list[Any]]:
        norm_zones = [normalize_zone(z) for z in zones if z and z.strip()] if zones else []
        filters: list[str] = []
        params: list[Any] = []
        if norm_zones:
            placeholders = ", ".join("?" for _ in norm_zones)
            filters.append(f"c.zone IN ({placeholders})")
            params.extend(norm_zones)
        if owner_id is not None:
            filters.append("d.owner_id = ?")
            params.append(owner_id)
        return (f"AND {' AND '.join(filters)}" if filters else ""), params

    def search_sync(
        self,
        query: str,
        *,
        top_k: int = 5,
        zones: list[str] | None = None,
        owner_id: str | None = None,
    ) -> list[SearchResult]:
        """Run synchronous FTS5 BM25 search with LIKE fallback across allowed zones."""
        fts_query = _build_fts_query(query)
        extra_where, filter_params = self._scope_filters(zones, owner_id)

        rows: list[sqlite3.Row] = []
        with self._lock:
            if fts_query:
                sql = f"""
                    SELECT c.chunk_id, c.doc_id, c.zone, c.filename, c.page_num, c.content
                    FROM kb_chunks_fts f
                    JOIN kb_chunks c ON c.chunk_id = f.rowid
                    JOIN kb_documents d ON d.doc_id = c.doc_id
                    WHERE kb_chunks_fts MATCH ?
                    {extra_where}
                    ORDER BY bm25(kb_chunks_fts)
                    LIMIT ?
                """
                rows = self._conn.execute(sql, [fts_query, *filter_params, top_k]).fetchall()

            if not rows and query.strip():
                like_term = f"%{query.strip()[:80]}%"
                sql_like = f"""
                    SELECT c.chunk_id, c.doc_id, c.zone, c.filename, c.page_num, c.content
                    FROM kb_chunks c
                    JOIN kb_documents d ON d.doc_id = c.doc_id
                    WHERE (c.content LIKE ? OR c.filename LIKE ?)
                    {extra_where}
                    LIMIT ?
                """
                rows = self._conn.execute(
                    sql_like, [like_term, like_term, *filter_params, top_k]
                ).fetchall()

        return self._rows_to_results(rows)

    def get_document_chunks_sync(
        self,
        doc_id_or_name: str | None = None,
        *,
        start_chunk: int = 0,
        limit: int = 8,
        zones: list[str] | None = None,
        owner_id: str | None = None,
    ) -> list[SearchResult]:
        """Read sequential chunks/pages from internal documents for summarization or browsing."""
        extra_where, filter_params = self._scope_filters(zones, owner_id)
        target = (doc_id_or_name or "").strip()
        target_clause = ""
        target_params: list[Any] = []
        if target and target.lower() != "all":
            target_clause = "AND (c.doc_id = ? OR LOWER(c.filename) LIKE ?)"
            target_params.extend([target, f"%{target.lower()}%"])

        safe_limit = max(1, min(16, limit))
        safe_offset = max(0, start_chunk)
        sql = f"""
            SELECT c.chunk_id, c.doc_id, c.zone, c.filename, c.page_num, c.content
            FROM kb_chunks c
            JOIN kb_documents d ON d.doc_id = c.doc_id
            WHERE 1=1
            {extra_where}
            {target_clause}
            ORDER BY d.created_at DESC, c.chunk_id ASC
            LIMIT ? OFFSET ?
        """
        with self._lock:
            rows = self._conn.execute(
                sql, [*filter_params, *target_params, safe_limit, safe_offset]
            ).fetchall()
        return self._rows_to_results(rows)

    async def read_document(
        self,
        doc_id_or_name: str | None = None,
        *,
        start_chunk: int = 0,
        limit: int = 8,
        zones: list[str] | None = None,
        owner_id: str | None = None,
    ) -> list[SearchResult]:
        """Read sequential document chunks asynchronously."""
        return await asyncio.to_thread(
            self.get_document_chunks_sync,
            doc_id_or_name,
            start_chunk=start_chunk,
            limit=limit,
            zones=zones,
            owner_id=owner_id,
        )

    def format_inventory(
        self,
        *,
        zones: list[str] | None = None,
        owner_id: str | None = None,
        max_docs: int = 20,
    ) -> str:
        """Return a concise inventory string of uploaded internal documents in scope."""
        docs = self.list_documents(owner_id=owner_id)
        if zones:
            allowed = {normalize_zone(z) for z in zones if z and z.strip()}
            if allowed:
                docs = [d for d in docs if d.get("zone") in allowed]
        if not docs:
            return "No internal documents uploaded in the selected zones."
        lines = [
            (
                f"- doc_id={d['doc_id']} | filename={d['filename']} | "
                f"zone={d['zone']} | chunks={d['chunk_count']}"
            )
            for d in docs[:max_docs]
        ]
        return "\n".join(lines)

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        zones: list[str] | None = None,
        owner_id: str | None = None,
    ) -> list[SearchResult]:
        """Retrieve matching internal document chunks asynchronously."""
        return await asyncio.to_thread(
            self.search_sync,
            query,
            top_k=top_k,
            zones=zones,
            owner_id=owner_id,
        )

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()


def build_internal_context_hint(settings: Any) -> str:
    """Summarize active internal KB scope and uploaded documents for graph prompts."""
    scope = getattr(settings, "search_scope", "web")
    if scope not in ("internal", "hybrid"):
        return ""
    db_path = Path(str(getattr(settings, "knowledge_base_path", "") or ""))
    if not db_path.is_file():
        return (
            f"\n\n[Internal Knowledge Base mode={scope}: database currently empty "
            "(0 documents uploaded).]"
        )
    kb = EnterpriseKnowledgeBase(db_path)
    try:
        inventory = kb.format_inventory(
            zones=getattr(settings, "knowledge_zones", None) or None,
            owner_id=getattr(settings, "knowledge_owner_id", None),
        )
    finally:
        kb.close()
    return (
        f"\n\n[Internal Knowledge Base mode={scope}]\n"
        "Uploaded internal documents accessible to the agent:\n"
        f"{inventory}\n"
        "Note: When the user asks to summarize, analyze, or check whether information exists in "
        "an uploaded document without exact keywords, do NOT ask for keywords; inspect the listed "
        "document(s) directly using read_internal_document or internal_search."
    )


async def abuild_internal_context_hint(settings: Any) -> str:
    """Non-blocking async wrapper around `build_internal_context_hint` for graph nodes."""
    if getattr(settings, "search_scope", "web") not in ("internal", "hybrid"):
        return ""
    return await asyncio.to_thread(build_internal_context_hint, settings)

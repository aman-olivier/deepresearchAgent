"""Persistent & in-memory TTL search cache wrapper to cut API costs (T8.3)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

from dra.providers.search import SearchProvider, SearchResult


class CachedSearchProvider(SearchProvider):
    """TTL cache (memory + optional persistent SQLite) wrapping any `SearchProvider`."""

    def __init__(
        self,
        inner: SearchProvider,
        *,
        ttl_seconds: float = 86400.0,
        cache_path: Path | str | None = None,
    ) -> None:
        self.inner = inner
        self.ttl_seconds = ttl_seconds
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[tuple[str, int, str | None], tuple[float, list[SearchResult]]] = {}
        self._db_lock = threading.Lock()
        self._inflight: dict[tuple[str, int, str | None], asyncio.Lock] = {}
        self._conn: sqlite3.Connection | None = None
        self.hits = 0
        self.misses = 0

    def _ensure_conn(self) -> sqlite3.Connection | None:
        if self.cache_path is None:
            return None
        if self._conn is not None:
            return self._conn
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.cache_path), check_same_thread=False)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS search_cache (
                cache_key TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()
        self._conn = conn
        return self._conn

    @staticmethod
    def _key_to_str(key: tuple[str, int, str | None]) -> str:
        return json.dumps(list(key), ensure_ascii=True)

    def _read_disk(self, key: tuple[str, int, str | None]) -> list[SearchResult] | None:
        if self.cache_path is None:
            return None
        key_str = self._key_to_str(key)
        now = time.time()
        with self._db_lock:
            conn = self._ensure_conn()
            if conn is None:
                return None
            row = conn.execute(
                "SELECT created_at, payload_json FROM search_cache WHERE cache_key = ?",
                (key_str,),
            ).fetchone()
            if row is None:
                return None
            created_at, payload_json = float(row[0]), str(row[1])
            if (now - created_at) >= self.ttl_seconds:
                conn.execute("DELETE FROM search_cache WHERE cache_key = ?", (key_str,))
                conn.commit()
                return None
        raw_list = json.loads(payload_json)
        return [SearchResult.model_validate(item) for item in raw_list]

    def _write_disk(self, key: tuple[str, int, str | None], results: list[SearchResult]) -> None:
        if self.cache_path is None or not results:
            return
        key_str = self._key_to_str(key)
        payload = json.dumps([r.model_dump() for r in results], ensure_ascii=True)
        now = time.time()
        with self._db_lock:
            conn = self._ensure_conn()
            if conn is None:
                return
            conn.execute(
                """
                INSERT OR REPLACE INTO search_cache (cache_key, created_at, payload_json)
                VALUES (?, ?, ?)
                """,
                (key_str, now, payload),
            )
            conn.commit()

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency: str | None = None,
    ) -> list[SearchResult]:
        key = (query.strip().lower(), max_results, recency)
        key_lock = self._inflight.setdefault(key, asyncio.Lock())
        async with key_lock:
            now_mono = time.monotonic()
            cached = self._cache.get(key)
            if cached is not None and (now_mono - cached[0]) < self.ttl_seconds:
                self.hits += 1
                return list(cached[1])

            disk_cached = await asyncio.to_thread(self._read_disk, key)
            if disk_cached is not None:
                self._cache[key] = (now_mono, list(disk_cached))
                self.hits += 1
                return list(disk_cached)

            self.misses += 1
            results = await self.inner.search(query, max_results=max_results, recency=recency)
            if results:
                self._cache[key] = (now_mono, list(results))
                await asyncio.to_thread(self._write_disk, key, results)
            return list(results)

    def close(self) -> None:
        """Close the underlying SQLite connection if opened."""
        if self._conn is not None:
            with self._db_lock:
                self._conn.close()
                self._conn = None

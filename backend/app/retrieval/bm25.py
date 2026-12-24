"""BM25 lexical retriever built per `(user_id, chunk_size_config)` from SQLite."""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.db import get_connection
from app.retrieval.base import BaseRetriever, RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used consistently for indexing and querying."""
    return _WORD_RE.findall(text.lower())


class BM25Retriever(BaseRetriever):
    """Sparse keyword retriever powered by BM25Okapi with tenant-scoped caching."""

    name = "bm25"

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        # Cache maps (user_id, chunk_size_config) -> (BM25Okapi, chunk_rows)
        self._cache: dict[tuple[str, int], tuple[BM25Okapi, list[sqlite3.Row], list[set[str]]]] = {}

    def invalidate(self, user_id: str | None = None, chunk_size_config: int | None = None) -> None:
        """Invalidate cached BM25 indexes after document upload or deletion."""
        with self._lock:
            if user_id is None:
                self._cache.clear()
                return
            keys_to_drop = [
                key
                for key in self._cache
                if key[0] == user_id and (chunk_size_config is None or key[1] == chunk_size_config)
            ]
            for key in keys_to_drop:
                self._cache.pop(key, None)

    def _get_index(
        self,
        user_id: str,
        chunk_size_config: int,
    ) -> tuple[BM25Okapi, list[sqlite3.Row], list[set[str]]] | None:
        key = (user_id, chunk_size_config)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        with get_connection(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.doc_id,
                    d.filename,
                    c.page_number,
                    c.text,
                    c.char_start,
                    c.char_end
                FROM chunks c
                JOIN documents d ON d.id = c.doc_id
                WHERE c.user_id = ? AND c.chunk_size_config = ?
                ORDER BY c.doc_id, c.chunk_index
                """,
                (user_id, chunk_size_config),
            ).fetchall()

        if not rows:
            return None

        tokenized_corpus = [tokenize_for_bm25(row["text"]) for row in rows]
        token_sets = [set(tokens) for tokens in tokenized_corpus]
        bm25 = BM25Okapi(tokenized_corpus)
        with self._lock:
            self._cache[key] = (bm25, rows, token_sets)
        return bm25, rows, token_sets

    def retrieve(
        self,
        query: str,
        user_id: str,
        chunk_size_config: int,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rank chunks using BM25Okapi strictly within `user_id`'s corpus.

        Requires at least one overlapping query token so unrelated queries return
        no hits, while still ranking matches on very small (e.g. 2-chunk) corpora
        where BM25Okapi's IDF term equals zero.
        """
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens or top_k <= 0:
            return []

        index_data = self._get_index(user_id, chunk_size_config)
        if index_data is None:
            return []

        bm25, rows, token_sets = index_data
        scores = bm25.get_scores(query_tokens)
        query_set = set(query_tokens)

        candidates: list[tuple[float, int, int]] = []
        for idx, token_set in enumerate(token_sets):
            overlap = len(query_set & token_set)
            if overlap == 0:
                continue
            candidates.append((float(scores[idx]), overlap, idx))

        # Rank by BM25 score first, breaking tiny-corpus ties by exact token overlap.
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        results: list[RetrievedChunk] = []
        for score, overlap, idx in candidates[:top_k]:
            row = rows[idx]
            display_score = score if score > 0.0 else round(overlap / len(query_set), 6)
            results.append(
                RetrievedChunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    filename=row["filename"],
                    page_number=int(row["page_number"]),
                    text=row["text"],
                    char_start=int(row["char_start"]),
                    char_end=int(row["char_end"]),
                    score=display_score,
                    retriever_name=self.name,
                )
            )
        return results

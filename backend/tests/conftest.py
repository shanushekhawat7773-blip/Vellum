"""Shared pytest fixtures for StudyRAG backend tests."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import get_connection, init_db
from app.main import create_app
from app.retrieval.base import RetrievedChunk
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import DenseRetriever
from app.retrieval.hybrid_rrf import HybridRRFRetriever
from app.retrieval.reranker import HybridRerankRetriever
from app.security.rate_limit import rate_limiter
from app.services import AppServices


class InMemoryVectorStore:
    """Deterministic bag-of-words cosine vector store for isolated unit/API tests."""

    def __init__(self) -> None:
        self._by_tenant: dict[tuple[str, int], dict[str, dict]] = {}

    @staticmethod
    def _vec(text: str) -> dict[str, float]:
        counts: dict[str, float] = {}
        for tok in text.lower().split():
            tok = tok.strip(".,;:!?()[]{}")
            if tok:
                counts[tok] = counts.get(tok, 0.0) + 1.0
        norm = sum(v * v for v in counts.values()) ** 0.5 or 1.0
        return {k: v / norm for k, v in counts.items()}

    def upsert_chunks(self, user_id: str, chunk_size_config: int, records: list[dict]) -> None:
        bucket = self._by_tenant.setdefault((user_id, chunk_size_config), {})
        for rec in records:
            bucket[rec["chunk_id"]] = {**rec, "user_id": user_id, "vec": self._vec(rec["text"])}

    def delete_document(self, user_id: str, doc_id: str, chunk_size_configs: list[int]) -> None:
        for cs in chunk_size_configs:
            bucket = self._by_tenant.get((user_id, cs), {})
            for cid in [k for k, v in bucket.items() if v["doc_id"] == doc_id]:
                bucket.pop(cid, None)

    def query(self, user_id: str, chunk_size_config: int, query_text: str, top_k: int) -> list[RetrievedChunk]:
        bucket = self._by_tenant.get((user_id, chunk_size_config), {})
        if not bucket:
            return []
        qvec = self._vec(query_text)
        scored = []
        for cid, rec in bucket.items():
            if rec["user_id"] != user_id:
                continue
            sim = sum(qvec.get(k, 0.0) * v for k, v in rec["vec"].items())
            scored.append((sim, cid, rec))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            RetrievedChunk(
                chunk_id=cid,
                doc_id=rec["doc_id"],
                filename=rec["filename"],
                page_number=int(rec["page_number"]),
                text=rec["text"],
                char_start=int(rec["char_start"]),
                char_end=int(rec["char_end"]),
                score=float(sim),
                retriever_name="dense",
            )
            for sim, cid, rec in scored[:top_k]
        ]


class KeywordOverlapCrossEncoder:
    """Deterministic cross-encoder test double scoring token overlap."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, passage in pairs:
            q_set = {w.strip(".,;:!?").lower() for w in query.split()}
            p_set = {w.strip(".,;:!?").lower() for w in passage.split()}
            scores.append(float(len(q_set & p_set)))
        return scores


def make_pdf_bytes(pages: list[str]) -> bytes:
    """Generate a real in-memory PDF via PyMuPDF for testing upload and parsing."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated test settings backed by a temporary directory."""
    return Settings(
        environment="test",
        log_level="INFO",
        data_dir=tmp_path / "data",
        gemini_api_key="super-secret-test-key-do-not-leak",
        llm_provider="gemini",
        session_cookie_name="studyrag_test_session",
        session_ttl_hours=1,
        max_upload_mb=5,
        max_pdf_pages=20,
    )


@pytest.fixture()
def test_services(test_settings: Settings) -> AppServices:
    """Provide AppServices using real BM25/RRF + deterministic vector/reranker doubles."""
    bm25 = BM25Retriever(db_path=test_settings.sqlite_path)
    vector_store = InMemoryVectorStore()
    dense = DenseRetriever(vector_store=vector_store)
    hybrid_rrf = HybridRRFRetriever(bm25_retriever=bm25, dense_retriever=dense)
    reranker = HybridRerankRetriever(
        hybrid_retriever=hybrid_rrf,
        cross_encoder=KeywordOverlapCrossEncoder(),
    )
    return AppServices(
        settings=test_settings,
        bm25=bm25,
        vector_store=vector_store,  # type: ignore[arg-type]
        dense=dense,
        hybrid_rrf=hybrid_rrf,
        hybrid_rerank=reranker,
        embedder=None,  # type: ignore[arg-type]
        cross_encoder=None,  # type: ignore[arg-type]
    )


@pytest.fixture()
def client(test_settings: Settings, test_services: AppServices) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to an isolated temporary SQLite DB."""
    rate_limiter.reset()
    test_settings.ensure_data_dirs()
    init_db(test_settings.sqlite_path)
    app = create_app(settings_override=test_settings, services_override=test_services)

    def override_get_db() -> Generator:
        with get_connection(test_settings.sqlite_path) as conn:
            yield conn

    from app.db import get_db

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client

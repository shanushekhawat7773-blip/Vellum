"""Hybrid RRF + Cross-Encoder reranker retriever."""

from __future__ import annotations

from typing import Protocol

from app.retrieval.base import BaseRetriever, RetrievedChunk


class CrossEncoderProtocol(Protocol):
    """Minimal protocol for cross-encoder scorers (allows clean test doubles)."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score each `(query, passage)` pair for relevance."""


class SentenceTransformerCrossEncoder:
    """Lazy wrapper around `sentence_transformers.CrossEncoder`."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score `(query, passage)` pairs with the cross-encoder."""
        model = self._load()
        raw_scores = model.predict(pairs)
        return [float(s) for s in raw_scores]


class HybridRerankRetriever(BaseRetriever):
    """Two-stage retriever: Hybrid RRF recall stage followed by Cross-Encoder reranking."""

    name = "hybrid_rerank"

    def __init__(
        self,
        hybrid_retriever: BaseRetriever,
        cross_encoder: CrossEncoderProtocol,
        candidate_k: int = 20,
    ) -> None:
        self._hybrid = hybrid_retriever
        self._cross_encoder = cross_encoder
        self._candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        user_id: str,
        chunk_size_config: int,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve top-N via hybrid RRF, then re-score jointly with a cross-encoder."""
        if not query.strip() or top_k <= 0:
            return []

        fetch_k = max(self._candidate_k, top_k)
        candidates = self._hybrid.retrieve(query, user_id, chunk_size_config, top_k=fetch_k)
        if not candidates:
            return []

        pairs = [(query, cand.text) for cand in candidates]
        scores = self._cross_encoder.predict(pairs)

        reranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        return [
            RetrievedChunk(
                chunk_id=cand.chunk_id,
                doc_id=cand.doc_id,
                filename=cand.filename,
                page_number=cand.page_number,
                text=cand.text,
                char_start=cand.char_start,
                char_end=cand.char_end,
                score=float(score),
                retriever_name=self.name,
            )
            for cand, score in reranked[:top_k]
        ]

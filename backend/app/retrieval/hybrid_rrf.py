"""Hybrid retriever combining BM25 and Dense via hand-written Reciprocal Rank Fusion."""

from __future__ import annotations

from app.retrieval.base import BaseRetriever, RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 5,
    retriever_name: str = "hybrid_rrf",
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF), from scratch.

    Formula:
        RRF_score(d) = sum over lists L containing d of  1 / (rrf_k + rank_L(d))

    where `rank_L(d)` is the 1-indexed position of chunk `d` in list `L`.
    RRF avoids score-scale mismatch between unbounded BM25 scores and bounded
    cosine similarity scores because it only uses rank positions.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    first_seen: dict[str, RetrievedChunk] = {}

    for results in ranked_lists:
        seen_in_list: set[str] = set()
        rank = 0
        for item in results:
            if item.chunk_id in seen_in_list:
                continue
            seen_in_list.add(item.chunk_id)
            rank += 1
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if item.chunk_id not in first_seen:
                first_seen[item.chunk_id] = item

    sorted_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))

    fused: list[RetrievedChunk] = []
    for cid in sorted_ids[:top_k]:
        base = first_seen[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                doc_id=base.doc_id,
                filename=base.filename,
                page_number=base.page_number,
                text=base.text,
                char_start=base.char_start,
                char_end=base.char_end,
                score=scores[cid],
                retriever_name=retriever_name,
            )
        )
    return fused


class HybridRRFRetriever(BaseRetriever):
    """Combines sparse BM25 and dense vector search using hand-written RRF."""

    name = "hybrid_rrf"

    def __init__(
        self,
        bm25_retriever: BaseRetriever,
        dense_retriever: BaseRetriever,
        rrf_k: int = 60,
        candidate_k: int = 20,
    ) -> None:
        self._bm25 = bm25_retriever
        self._dense = dense_retriever
        self._rrf_k = rrf_k
        self._candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        user_id: str,
        chunk_size_config: int,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Fetch candidates from BM25 and Dense, then fuse with RRF."""
        if not query.strip() or top_k <= 0:
            return []

        fetch_k = max(self._candidate_k, top_k)
        bm25_hits = self._bm25.retrieve(query, user_id, chunk_size_config, top_k=fetch_k)
        dense_hits = self._dense.retrieve(query, user_id, chunk_size_config, top_k=fetch_k)
        return reciprocal_rank_fusion(
            ranked_lists=[bm25_hits, dense_hits],
            rrf_k=self._rrf_k,
            top_k=top_k,
            retriever_name=self.name,
        )

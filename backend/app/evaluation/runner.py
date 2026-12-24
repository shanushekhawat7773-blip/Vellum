"""Evaluation and chunk-size experiment runner using hand-written metrics."""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from app.evaluation.dataset import EvalQuestion
from app.evaluation.metrics import (
    aggregate_metrics,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.llm.answer_engine import (
    REFUSAL_TEXT,
    SYSTEM_PROMPT,
    build_grounded_prompt,
    extract_verified_citations,
    is_refusal_response,
)
from app.llm.base import BaseLLMClient
from app.retrieval.base import BaseRetriever


def evaluate_retriever(
    retriever: BaseRetriever,
    questions: list[EvalQuestion],
    user_id: str,
    chunk_size_config: int,
    top_k: int = 5,
    llm_client: BaseLLMClient | None = None,
) -> dict[str, Any]:
    """Run real evaluation over `questions` for one retriever and chunk size.

    When `llm_client` is provided, also measures refusal accuracy, citation
    accuracy, and end-to-end latency. When omitted, runs fast retrieval-only
    evaluation (Recall@5, MRR, retrieval latency).
    """
    per_question: list[dict[str, Any]] = []

    for item in questions:
        t0 = time.perf_counter()
        hits = retriever.retrieve(
            query=item.question,
            user_id=user_id,
            chunk_size_config=chunk_size_config,
            top_k=top_k,
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        retrieved_pages = [(h.filename, h.page_number) for h in hits]
        recall_at_5: float | None = None
        reciprocal_rank: float | None = None

        if item.answerable and item.expected_page is not None:
            recall_at_5 = compute_recall_at_k(
                retrieved_pages,
                expected_file=item.expected_file,
                expected_page=item.expected_page,
                k=5,
            )
            reciprocal_rank = compute_reciprocal_rank(
                retrieved_pages,
                expected_file=item.expected_file,
                expected_page=item.expected_page,
            )

        refused: bool | None = None
        citation_hit: float | None = None
        total_ms: float | None = None
        cited_pages: list[dict[str, Any]] = []
        invalid_citations: list[int] = []
        answer_preview: str | None = None

        if llm_client is not None:
            if not hits:
                answer = REFUSAL_TEXT
                total_ms = retrieval_ms
            else:
                prompt = build_grounded_prompt(item.question, hits)
                answer = llm_client.generate(SYSTEM_PROMPT, prompt)
                total_ms = (time.perf_counter() - t0) * 1000.0

            refused = is_refusal_response(answer)
            verified, invalid_citations = extract_verified_citations(answer, hits)
            cited_pages = [
                {"filename": c.filename, "page_number": c.page_number, "marker_id": c.marker_id}
                for c in verified
            ]
            answer_preview = answer[:300]

            if item.answerable and not refused and item.expected_page is not None:
                if verified and not invalid_citations:
                    matches = any(
                        c.filename.strip().lower() == item.expected_file.strip().lower()
                        and c.page_number == item.expected_page
                        for c in verified
                    )
                    citation_hit = 1.0 if matches else 0.0
                else:
                    citation_hit = 0.0

        per_question.append(
            {
                "question": item.question,
                "answerable": item.answerable,
                "expected_file": item.expected_file,
                "expected_page": item.expected_page,
                "retrieved": [
                    {"filename": h.filename, "page_number": h.page_number, "score": round(h.score, 4)}
                    for h in hits
                ],
                "recall_at_5": recall_at_5,
                "reciprocal_rank": reciprocal_rank,
                "refused": refused,
                "citation_hit": citation_hit,
                "cited_pages": cited_pages,
                "invalid_citations": invalid_citations,
                "answer_preview": answer_preview,
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "total_latency_ms": round(total_ms, 2) if total_ms is not None else None,
            }
        )

    metrics = aggregate_metrics(per_question)
    return {
        "retriever_name": retriever.name,
        "chunk_size_config": chunk_size_config,
        "with_llm": llm_client is not None,
        "metrics": asdict(metrics),
        "per_question": per_question,
    }

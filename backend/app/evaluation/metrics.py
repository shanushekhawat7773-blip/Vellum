"""From-scratch retrieval and answer evaluation metrics (no evaluation libraries)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationMetrics:
    """Aggregated evaluation metrics computed across a real benchmark run."""

    total_questions: int
    answerable_count: int
    unanswerable_count: int
    recall_at_5: float | None
    mrr: float | None
    correct_refusal_rate: float | None
    false_refusal_rate: float | None
    refusal_accuracy: float | None
    citation_accuracy: float | None
    latency_retrieval_p50_ms: float | None
    latency_retrieval_p95_ms: float | None
    latency_total_p50_ms: float | None


def _matches_target(
    filename: str,
    page_number: int,
    expected_file: str,
    expected_page: int,
) -> bool:
    """Check case-insensitive filename + exact page match."""
    return filename.strip().lower() == expected_file.strip().lower() and int(page_number) == int(expected_page)


def compute_recall_at_k(
    retrieved_pages: list[tuple[str, int]],
    expected_file: str,
    expected_page: int,
    k: int = 5,
) -> float:
    """Return 1.0 if `(expected_file, expected_page)` appears in top `k`, else 0.0."""
    for filename, page_number in retrieved_pages[:k]:
        if _matches_target(filename, page_number, expected_file, expected_page):
            return 1.0
    return 0.0


def compute_reciprocal_rank(
    retrieved_pages: list[tuple[str, int]],
    expected_file: str,
    expected_page: int,
) -> float:
    """Return `1 / rank` (1-indexed) of the first matching `(file, page)`, or 0.0."""
    for rank, (filename, page_number) in enumerate(retrieved_pages, start=1):
        if _matches_target(filename, page_number, expected_file, expected_page):
            return 1.0 / rank
    return 0.0


def compute_mrr(reciprocal_ranks: list[float]) -> float | None:
    """Compute Mean Reciprocal Rank (MRR) from scratch."""
    if not reciprocal_ranks:
        return None
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def compute_percentile(values: list[float], percentile: float) -> float | None:
    """Compute a linear-interpolated percentile without external dependencies."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (percentile / 100.0) * (len(ordered) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[lower]
    fraction = pos - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def aggregate_metrics(records: list[dict]) -> EvaluationMetrics:
    """Aggregate per-question evaluation outcomes into summary metrics.

    Each record dict expects:
      - `answerable`: bool
      - `recall_at_5`: float | None (answerable only)
      - `reciprocal_rank`: float | None (answerable only)
      - `refused`: bool | None (when LLM ran)
      - `citation_hit`: float | None (answerable & answered only)
      - `retrieval_latency_ms`: float
      - `total_latency_ms`: float | None
    """
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]

    recalls = [float(r["recall_at_5"]) for r in answerable if r.get("recall_at_5") is not None]
    rrs = [float(r["reciprocal_rank"]) for r in answerable if r.get("reciprocal_rank") is not None]

    correct_refusal_values = [1.0 if r["refused"] else 0.0 for r in unanswerable if r.get("refused") is not None]
    false_refusal_values = [1.0 if r["refused"] else 0.0 for r in answerable if r.get("refused") is not None]
    refusal_acc_values = [
        1.0 if (bool(r["refused"]) == (not bool(r["answerable"]))) else 0.0
        for r in records
        if r.get("refused") is not None
    ]
    citation_values = [float(r["citation_hit"]) for r in answerable if r.get("citation_hit") is not None]

    ret_latencies = [float(r["retrieval_latency_ms"]) for r in records if r.get("retrieval_latency_ms") is not None]
    tot_latencies = [float(r["total_latency_ms"]) for r in records if r.get("total_latency_ms") is not None]

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    def _round_opt(val: float | None) -> float | None:
        return round(val, 2) if val is not None else None

    return EvaluationMetrics(
        total_questions=len(records),
        answerable_count=len(answerable),
        unanswerable_count=len(unanswerable),
        recall_at_5=_mean(recalls),
        mrr=_mean(rrs),
        correct_refusal_rate=_mean(correct_refusal_values),
        false_refusal_rate=_mean(false_refusal_values),
        refusal_accuracy=_mean(refusal_acc_values),
        citation_accuracy=_mean(citation_values),
        latency_retrieval_p50_ms=_round_opt(compute_percentile(ret_latencies, 50.0)),
        latency_retrieval_p95_ms=_round_opt(compute_percentile(ret_latencies, 95.0)),
        latency_total_p50_ms=_round_opt(compute_percentile(tot_latencies, 50.0)),
    )

"""Phase 5 tests: CSV validation, hand-written Recall@5, MRR, refusal, citation accuracy, and API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.evaluation.dataset import DatasetValidationError, parse_eval_csv
from app.evaluation.metrics import (
    aggregate_metrics,
    compute_mrr,
    compute_percentile,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from tests.conftest import make_pdf_bytes


def test_hand_written_recall_mrr_and_percentiles() -> None:
    hits = [("a.pdf", 1), ("b.pdf", 4), ("c.pdf", 2)]
    assert compute_recall_at_k(hits, "b.pdf", 4, k=5) == 1.0
    assert compute_recall_at_k(hits, "b.pdf", 4, k=1) == 0.0
    assert compute_reciprocal_rank(hits, "b.pdf", 4) == 0.5
    assert compute_reciprocal_rank(hits, "missing.pdf", 9) == 0.0
    assert compute_mrr([1.0, 0.5, 0.0]) == pytest.approx(0.5)
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)


def test_aggregate_metrics_computes_refusal_and_citation_rates() -> None:
    records = [
        {"answerable": True, "recall_at_5": 1.0, "reciprocal_rank": 1.0, "refused": False, "citation_hit": 1.0, "retrieval_latency_ms": 10.0, "total_latency_ms": 200.0},
        {"answerable": True, "recall_at_5": 0.0, "reciprocal_rank": 0.0, "refused": True, "citation_hit": None, "retrieval_latency_ms": 20.0, "total_latency_ms": 180.0},
        {"answerable": False, "recall_at_5": None, "reciprocal_rank": None, "refused": True, "citation_hit": None, "retrieval_latency_ms": 15.0, "total_latency_ms": 150.0},
    ]
    m = aggregate_metrics(records)
    assert m.recall_at_5 == 0.5
    assert m.mrr == 0.5
    assert m.correct_refusal_rate == 1.0
    assert m.false_refusal_rate == 0.5
    assert m.refusal_accuracy == pytest.approx(0.6667, abs=1e-4)
    assert m.citation_accuracy == 1.0


def test_parse_eval_csv_validates_schema() -> None:
    valid = (
        "question,expected_file,expected_page,answerable\n"
        '"What is PCA?",stats.pdf,2,true\n'
        '"What is the exam date?",,,false\n'
    )
    rows = parse_eval_csv(valid)
    assert len(rows) == 2
    assert rows[0].expected_page == 2
    assert rows[1].answerable is False

    with pytest.raises(DatasetValidationError):
        parse_eval_csv("question,file\nHello,a.pdf\n")

    with pytest.raises(DatasetValidationError):
        parse_eval_csv("question,expected_file,expected_page,answerable\nHello,,2,true\n")


def test_evaluation_endpoint_runs_and_persists_real_metrics(client: TestClient) -> None:
    client.post("/api/auth/register", json={"email": "eval@uni.edu", "password": "StrongPassword123!"})
    pdf = make_pdf_bytes(
        [
            "Bayes theorem relates conditional probability to prior and likelihood distributions.",
            "Principal component analysis projects data onto orthogonal directions of maximum variance.",
        ]
    )
    client.post("/api/documents/upload", files={"file": ("stats.pdf", pdf, "application/pdf")}, data={"chunk_size": "500"})

    eval_csv = (
        "question,expected_file,expected_page,answerable\n"
        "How does Bayes theorem relate probability?,stats.pdf,1,true\n"
        "What does principal component analysis do?,stats.pdf,2,true\n"
        "What is the cafeteria menu?,,,false\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/evaluation/run",
        files={"file": ("mini_eval.csv", eval_csv, "text/csv")},
        data={"retrievers": "bm25,hybrid_rrf", "chunk_size": "500", "include_llm": "false"},
    )
    assert resp.status_code == 200
    runs = resp.json()
    assert len(runs) == 2
    for run in runs:
        assert run["metrics"]["recall_at_5"] == 1.0
        assert run["metrics"]["mrr"] == 1.0
        assert run["metrics"]["answerable_count"] == 2
        assert run["metrics"]["unanswerable_count"] == 1

    history = client.get("/api/evaluation/runs")
    assert history.status_code == 200
    assert len(history.json()) == 2

"""Phase 3 tests: BM25, Dense, hand-written RRF, Cross-Encoder reranking, and tenant isolation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.retrieval.base import RetrievedChunk
from app.retrieval.hybrid_rrf import reciprocal_rank_fusion
from app.services import AppServices
from tests.conftest import make_pdf_bytes


def _chunk(cid: str, page: int, score: float, retriever: str = "bm25") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id="d1",
        filename="course.pdf",
        page_number=page,
        text=f"text for {cid}",
        char_start=0,
        char_end=10,
        score=score,
        retriever_name=retriever,
    )


def test_reciprocal_rank_fusion_exact_math() -> None:
    list_a = [_chunk("a", 1, 10.0), _chunk("b", 2, 5.0), _chunk("c", 3, 1.0)]
    list_b = [_chunk("b", 2, 0.9, "dense"), _chunk("d", 4, 0.8, "dense"), _chunk("a", 1, 0.7, "dense")]

    fused = reciprocal_rank_fusion([list_a, list_b], rrf_k=60, top_k=4)
    scores = {c.chunk_id: c.score for c in fused}

    # 'b' is rank 2 in A and rank 1 in B -> 1/62 + 1/61
    expected_b = 1.0 / 62 + 1.0 / 61
    expected_a = 1.0 / 61 + 1.0 / 63
    assert abs(scores["b"] - expected_b) < 1e-12
    assert abs(scores["a"] - expected_a) < 1e-12
    assert fused[0].chunk_id == "b"
    assert fused[1].chunk_id == "a"
    assert all(c.retriever_name == "hybrid_rrf" for c in fused)


def test_all_four_retrievers_share_interface_and_isolate_users(
    client: TestClient,
    test_services: AppServices,
) -> None:
    alice = client.post("/api/auth/register", json={"email": "r_alice@uni.edu", "password": "StrongPassword123!"}).json()
    pdf_alice = make_pdf_bytes(
        [
            "Reciprocal rank fusion combines ranked lists from lexical and semantic search without score scaling.",
            "Eigenvalues and eigenvectors describe invariant directions under linear transformations.",
        ]
    )
    client.post("/api/documents/upload", files={"file": ("retrieval.pdf", pdf_alice, "application/pdf")}, data={"chunk_size": "500"})

    client.post("/api/auth/logout")
    bob = client.post("/api/auth/register", json={"email": "r_bob@uni.edu", "password": "StrongPassword123!"}).json()
    pdf_bob = make_pdf_bytes(["Photosynthesis converts light energy into chemical energy inside chloroplasts."])
    client.post("/api/documents/upload", files={"file": ("bio.pdf", pdf_bob, "application/pdf")}, data={"chunk_size": "500"})

    for name in ("bm25", "dense", "hybrid_rrf", "hybrid_rerank"):
        retriever = test_services.get_retriever(name)
        alice_hits = retriever.retrieve("reciprocal rank fusion", user_id=alice["id"], chunk_size_config=500, top_k=3)
        assert len(alice_hits) >= 1
        assert alice_hits[0].filename == "retrieval.pdf"
        assert alice_hits[0].page_number == 1
        assert alice_hits[0].retriever_name == name

        # Bob must NEVER receive Alice's chunks.
        bob_hits = retriever.retrieve("reciprocal rank fusion", user_id=bob["id"], chunk_size_config=500, top_k=3)
        assert all(hit.filename != "retrieval.pdf" for hit in bob_hits)

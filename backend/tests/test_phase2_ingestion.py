"""Phase 2 tests: PDF validation, parsing, scanned/broken detection, chunking, truncation warnings, and delete."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import ExtractedPage
from tests.conftest import make_pdf_bytes


def _auth_user(client: TestClient, email: str) -> None:
    resp = client.post("/api/auth/register", json={"email": email, "password": "StrongPassword123!"})
    assert resp.status_code == 201


def test_chunk_pages_preserves_exact_offsets_and_warns_on_truncation() -> None:
    long_text = " ".join(f"token{i}" for i in range(420))
    pages = [ExtractedPage(page_number=1, text=long_text, char_count=len(long_text), is_low_text=False)]

    result = chunk_pages(
        pages=pages,
        chunk_size=300,
        overlap_ratio=0.15,
        embed_model="sentence-transformers/all-MiniLM-L6-v2",
        embed_limit=256,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        rerank_limit=512,
    )

    assert result.total_chunks >= 2
    assert result.truncated_embed_count >= 1
    assert any("256 tokens" in w for w in result.warnings)
    # Exact character offsets must reconstruct the original substring verbatim.
    for chunk in result.chunks:
        assert long_text[chunk.char_start : chunk.char_end] == chunk.text


def test_upload_valid_pdf_lists_pages_and_renders_image(client: TestClient) -> None:
    _auth_user(client, "ingester@uni.edu")
    pdf_data = make_pdf_bytes(
        [
            "Gradient descent minimizes a differentiable loss function by moving opposite the gradient.",
            "Backpropagation applies the chain rule layer by layer to compute parameter gradients.",
        ]
    )

    resp = client.post(
        "/api/documents/upload",
        files={"file": ("../../ml_notes.pdf", pdf_data, "application/pdf")},
        data={"chunk_size": "500"},
    )
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["filename"] == "ml_notes.pdf"  # traversal stripped
    assert doc["page_count"] == 2
    assert doc["status"] == "ready"
    assert doc["total_chunks"] == 2
    assert doc["vector_indexed"] is True

    page_resp = client.get(f"/api/documents/{doc['id']}/pages/2")
    assert page_resp.status_code == 200
    assert "chain rule" in page_resp.json()["text"]

    img_resp = client.get(f"/api/documents/{doc['id']}/pages/1/image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert img_resp.content.startswith(b"\x89PNG")


def test_upload_rejects_non_pdf_fake_pdf_and_corrupted_pdf(client: TestClient) -> None:
    _auth_user(client, "validator@uni.edu")

    wrong_ext = client.post("/api/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert wrong_ext.status_code == 400

    fake_pdf = client.post("/api/documents/upload", files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")})
    assert fake_pdf.status_code == 400

    corrupt_pdf = client.post("/api/documents/upload", files={"file": ("broken.pdf", b"%PDF-1.4\nbroken", "application/pdf")})
    assert corrupt_pdf.status_code == 422


def test_upload_detects_scanned_empty_text_pdf(client: TestClient) -> None:
    _auth_user(client, "scanner@uni.edu")
    blank_pdf = make_pdf_bytes(["", ""])
    resp = client.post("/api/documents/upload", files={"file": ("scan.pdf", blank_pdf, "application/pdf")})
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "scanned_no_text"
    assert "scanned" in body["error_message"].lower()


def test_cross_user_document_isolation_and_cascading_delete(client: TestClient) -> None:
    _auth_user(client, "alice@uni.edu")
    pdf_data = make_pdf_bytes(["Alice secret thesis on transformers and attention heads."])
    doc_id = client.post("/api/documents/upload", files={"file": ("alice.pdf", pdf_data, "application/pdf")}).json()["id"]

    # Bob must not see, view, or delete Alice's document.
    client.post("/api/auth/logout")
    _auth_user(client, "bob@uni.edu")
    assert client.get("/api/documents").json() == []
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert client.get(f"/api/documents/{doc_id}/pages/1").status_code == 404
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404

    # Alice can delete her own document cleanly.
    client.post("/api/auth/logout")
    client.post("/api/auth/login", json={"email": "alice@uni.edu", "password": "StrongPassword123!"})
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get("/api/documents").json() == []

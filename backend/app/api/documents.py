"""Document upload, listing, page viewing, and cascading deletion routes."""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.db import get_db
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import (
    PDFValidationError,
    extract_single_page,
    parse_pdf,
    render_page_png,
    validate_pdf_bytes,
)
from app.ingestion.token_limits import build_truncation_warnings, get_model_token_limit
from app.logging_config import get_logger
from app.security.auth import AuthenticatedUser, get_current_user, utc_now
from app.security.rate_limit import rate_limiter
from app.security.sanitize import sanitize_filename
from app.services import AppServices

router = APIRouter(prefix="/api/documents", tags=["documents"])
logger = get_logger("api.documents")


def get_services(request: Request) -> AppServices:
    """Resolve the shared AppServices attached to `app.state`."""
    return request.app.state.services


class DocumentResponse(BaseModel):
    """Public metadata for one user-owned PDF document."""

    id: str
    filename: str
    size_bytes: int
    page_count: int
    status: str
    error_message: str | None
    chunk_size_config: int | None
    total_chunks: int
    truncated_chunks: int
    warnings: list[str]
    vector_indexed: bool
    created_at: str


_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB


async def _read_upload_bounded(file: UploadFile, max_upload_mb: int) -> bytes:
    """Read an UploadFile incrementally and abort early if it exceeds `max_upload_mb`."""
    max_bytes = max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds the {max_upload_mb} MB upload limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _row_to_doc_response(row: sqlite3.Row, settings: Settings) -> DocumentResponse:
    warnings: list[str] = []
    if row["chunk_size_config"] and row["truncated_chunks"] > 0:
        embed_limit = get_model_token_limit(settings.embedding_model)
        rerank_limit = get_model_token_limit(settings.reranker_model)
        warnings = build_truncation_warnings(
            chunk_size=int(row["chunk_size_config"]),
            embed_model=settings.embedding_model,
            embed_limit=embed_limit,
            rerank_model=settings.reranker_model,
            rerank_limit=rerank_limit,
            truncated_embed_count=int(row["truncated_chunks"]),
            truncated_rerank_count=0,
            total_chunks=int(row["total_chunks"]),
        )
    row_keys = set(row.keys())
    vector_indexed = bool(row["vector_indexed"]) if "vector_indexed" in row_keys else False
    return DocumentResponse(
        id=row["id"],
        filename=row["filename"],
        size_bytes=int(row["size_bytes"]),
        page_count=int(row["page_count"]),
        status=row["status"],
        error_message=row["error_message"],
        chunk_size_config=int(row["chunk_size_config"]) if row["chunk_size_config"] is not None else None,
        total_chunks=int(row["total_chunks"]),
        truncated_chunks=int(row["truncated_chunks"]),
        warnings=warnings,
        vector_indexed=vector_indexed,
        created_at=row["created_at"],
    )


def _get_owned_document(
    conn: sqlite3.Connection,
    doc_id: str,
    user_id: str,
) -> sqlite3.Row:
    """Fetch a document strictly owned by `user_id`, returning 404 otherwise."""
    row = conn.execute(
        "SELECT * FROM documents WHERE id = ? AND user_id = ?",
        (doc_id, user_id),
    ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return row


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int | None = Form(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
    services: AppServices = Depends(get_services),
) -> DocumentResponse:
    """Validate, store, parse, chunk, and index a course PDF for the current user."""
    rate_limiter.check(f"upload:{current_user.id}", max_requests=20, window_seconds=60)

    raw_name = file.filename or "document.pdf"
    clean_name = sanitize_filename(raw_name)
    data = await _read_upload_bounded(file, settings.max_upload_mb)

    try:
        validate_pdf_bytes(data, raw_name, max_upload_mb=settings.max_upload_mb)
    except PDFValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    doc_id = str(uuid.uuid4())
    user_dir = settings.uploads_dir / current_user.id
    user_dir.mkdir(parents=True, exist_ok=True)
    storage_path = user_dir / f"{doc_id}.pdf"
    storage_path.write_bytes(data)

    sha256 = hashlib.sha256(data).hexdigest()
    now = utc_now().isoformat()
    effective_chunk_size = chunk_size or settings.default_chunk_size
    if not (64 <= effective_chunk_size <= 4000):
        storage_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_size must be between 64 and 4000 tokens.",
        )

    try:
        parsed = await anyio.to_thread.run_sync(parse_pdf, storage_path, settings.max_pdf_pages)
    except PDFValidationError as exc:
        storage_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    if parsed.is_likely_scanned:
        error_msg = (
            "This PDF appears to be scanned or image-only (almost no extractable text). "
            "Upload a text-searchable PDF or run OCR before uploading."
        )
        conn.execute(
            """
            INSERT INTO documents (
                id, user_id, filename, storage_path, size_bytes, page_count,
                sha256, status, error_message, chunk_size_config, total_chunks,
                truncated_chunks, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                current_user.id,
                clean_name,
                str(storage_path),
                len(data),
                parsed.page_count,
                sha256,
                "scanned_no_text",
                error_msg,
                effective_chunk_size,
                0,
                0,
                now,
            ),
        )
        conn.commit()
        logger.info("document_scanned_detected", extra={"doc_id": doc_id, "pages": parsed.page_count})
        return DocumentResponse(
            id=doc_id,
            filename=clean_name,
            size_bytes=len(data),
            page_count=parsed.page_count,
            status="scanned_no_text",
            error_message=error_msg,
            chunk_size_config=effective_chunk_size,
            total_chunks=0,
            truncated_chunks=0,
            warnings=[],
            vector_indexed=False,
            created_at=now,
        )

    embed_limit = get_model_token_limit(settings.embedding_model)
    rerank_limit = get_model_token_limit(settings.reranker_model)
    chunk_result = chunk_pages(
        pages=parsed.pages,
        chunk_size=effective_chunk_size,
        overlap_ratio=settings.default_chunk_overlap_ratio,
        embed_model=settings.embedding_model,
        embed_limit=embed_limit,
        rerank_model=settings.reranker_model,
        rerank_limit=rerank_limit,
    )

    conn.execute(
        """
        INSERT INTO documents (
            id, user_id, filename, storage_path, size_bytes, page_count,
            sha256, status, error_message, chunk_size_config, total_chunks,
            truncated_chunks, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            doc_id,
            current_user.id,
            clean_name,
            str(storage_path),
            len(data),
            parsed.page_count,
            sha256,
            "ready",
            None,
            effective_chunk_size,
            chunk_result.total_chunks,
            chunk_result.truncated_embed_count,
            now,
        ),
    )

    vector_records: list[dict[str, Any]] = []
    for chunk in chunk_result.chunks:
        chunk_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO chunks (
                id, doc_id, user_id, page_number, chunk_index, chunk_size_config,
                text, char_start, char_end, token_count, truncated_embed,
                truncated_rerank, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk_id,
                doc_id,
                current_user.id,
                chunk.page_number,
                chunk.chunk_index,
                effective_chunk_size,
                chunk.text,
                chunk.char_start,
                chunk.char_end,
                chunk.token_count,
                int(chunk.truncated_embed),
                int(chunk.truncated_rerank),
                now,
            ),
        )
        vector_records.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "filename": clean_name,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
            }
        )
    conn.commit()

    # Invalidate BM25 cache so lexical retrieval immediately sees the new document.
    services.bm25.invalidate(user_id=current_user.id, chunk_size_config=effective_chunk_size)

    # Attempt dense vector indexing off the event loop; persist real state honestly.
    vector_indexed = True
    warnings = list(chunk_result.warnings)
    try:
        await anyio.to_thread.run_sync(
            services.vector_store.upsert_chunks,
            current_user.id,
            effective_chunk_size,
            vector_records,
        )
    except Exception as exc:
        vector_indexed = False
        warnings.append(
            f"Vector indexing skipped ({type(exc).__name__}). BM25 retrieval is ready; install sentence-transformers and chromadb for dense/hybrid search."
        )
        logger.warning("vector_index_failed", extra={"doc_id": doc_id, "error_type": type(exc).__name__})

    conn.execute(
        "UPDATE documents SET vector_indexed = ? WHERE id = ? AND user_id = ?",
        (int(vector_indexed), doc_id, current_user.id),
    )
    conn.commit()

    logger.info(
        "document_uploaded",
        extra={
            "doc_id": doc_id,
            "user_id": current_user.id,
            "pages": parsed.page_count,
            "chunks": chunk_result.total_chunks,
            "truncated_embed": chunk_result.truncated_embed_count,
            "vector_indexed": vector_indexed,
        },
    )

    return DocumentResponse(
        id=doc_id,
        filename=clean_name,
        size_bytes=len(data),
        page_count=parsed.page_count,
        status="ready",
        error_message=None,
        chunk_size_config=effective_chunk_size,
        total_chunks=chunk_result.total_chunks,
        truncated_chunks=chunk_result.truncated_embed_count,
        warnings=warnings,
        vector_indexed=vector_indexed,
        created_at=now,
    )


@router.get("", response_model=list[DocumentResponse])
def list_documents(
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[DocumentResponse]:
    """List only the authenticated user's uploaded documents."""
    rows = conn.execute(
        "SELECT * FROM documents WHERE user_id = ? ORDER BY created_at DESC",
        (current_user.id,),
    ).fetchall()
    return [_row_to_doc_response(row, settings) for row in rows]


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Return metadata for a single document owned by the current user."""
    row = _get_owned_document(conn, doc_id, current_user.id)
    return _row_to_doc_response(row, settings)


@router.get("/{doc_id}/pages/{page_number}")
def get_document_page(
    doc_id: str,
    page_number: int,
    response: Response,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict[str, Any]:
    """Return extracted text of a single page (fast path) for highlighted source viewing."""
    row = _get_owned_document(conn, doc_id, current_user.id)
    storage_path = Path(row["storage_path"])
    if not storage_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF file missing on disk.")

    try:
        page, page_count = extract_single_page(storage_path, page_number)
    except PDFValidationError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    response.headers["Cache-Control"] = "private, max-age=300"
    return {
        "doc_id": doc_id,
        "filename": row["filename"],
        "page_number": page.page_number,
        "page_count": page_count,
        "text": page.text,
    }


@router.get("/{doc_id}/pages/{page_number}/image")
def get_document_page_image(
    doc_id: str,
    page_number: int,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    """Render a PNG image of one PDF page owned by the current user."""
    row = _get_owned_document(conn, doc_id, current_user.id)
    storage_path = Path(row["storage_path"])
    if not storage_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF file missing on disk.")

    try:
        png_bytes = render_page_png(storage_path, page_number)
    except PDFValidationError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )


@router.delete("/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_document(
    doc_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
    services: AppServices = Depends(get_services),
) -> Response:
    """Delete a PDF and all derived chunks, vectors, cached BM25 indexes, and disk file."""
    row = _get_owned_document(conn, doc_id, current_user.id)

    chunk_size_rows = conn.execute(
        "SELECT DISTINCT chunk_size_config FROM chunks WHERE doc_id = ? AND user_id = ?",
        (doc_id, current_user.id),
    ).fetchall()
    chunk_sizes = [int(r["chunk_size_config"]) for r in chunk_size_rows]

    conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (doc_id, current_user.id))
    conn.commit()

    storage_path = Path(row["storage_path"])
    storage_path.unlink(missing_ok=True)

    services.bm25.invalidate(user_id=current_user.id)
    try:
        services.vector_store.delete_document(current_user.id, doc_id, chunk_sizes)
    except Exception:
        pass

    logger.info("document_deleted", extra={"doc_id": doc_id, "user_id": current_user.id})
    return Response(status_code=status.HTTP_204_NO_CONTENT)

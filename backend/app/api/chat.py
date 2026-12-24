"""Streaming RAG chat endpoint (SSE) and conversation history routes."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.db import get_connection, get_db
from app.llm.answer_engine import (
    REFUSAL_TEXT,
    SYSTEM_PROMPT,
    build_grounded_prompt,
    build_source_preview,
    extract_verified_citations,
    is_refusal_response,
)
from app.llm.base import LLMProviderError
from app.logging_config import get_logger
from app.security.auth import AuthenticatedUser, get_current_user, utc_now
from app.security.rate_limit import rate_limiter
from app.services import AppServices

router = APIRouter(prefix="/api/chat", tags=["chat"])
logger = get_logger("api.chat")


def get_services(request: Request) -> AppServices:
    """Resolve the shared AppServices attached to `app.state`."""
    return request.app.state.services


class ChatStreamRequest(BaseModel):
    """Request body for streaming Q&A over the user's uploaded PDFs."""

    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = None
    retriever: Literal["bm25", "dense", "hybrid_rrf", "hybrid_rerank"] = "bm25"
    chunk_size: int | None = Field(default=None, ge=64, le=4000)
    top_k: int = Field(default=5, ge=1, le=12)
    llm_provider: Literal["gemini", "ollama"] | None = None


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.get("/conversations")
def list_conversations(
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> list[dict[str, Any]]:
    """List the current user's conversations ordered by most recently updated."""
    rows = conn.execute(
        """
        SELECT id, title, created_at, updated_at
        FROM conversations
        WHERE user_id = ?
        ORDER BY updated_at DESC
        """,
        (current_user.id,),
    ).fetchall()
    return [dict(r) for r in rows]


@router.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return messages for one conversation owned by the current user."""
    conv = conn.execute(
        "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
        (conversation_id, current_user.id),
    ).fetchone()
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    rows = conn.execute(
        """
        SELECT id, role, content, citations_json, retriever_name, llm_provider, latency_ms, created_at
        FROM messages
        WHERE conversation_id = ? AND user_id = ?
        ORDER BY created_at ASC
        """,
        (conversation_id, current_user.id),
    ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["citations"] = json.loads(item.pop("citations_json") or "[]")
        result.append(item)
    return result


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_conversation(
    conversation_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    """Delete one conversation and all its messages for the current user."""
    cur = conn.execute(
        "DELETE FROM conversations WHERE id = ? AND user_id = ?",
        (conversation_id, current_user.id),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/stream")
def stream_answer(
    payload: ChatStreamRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    services: AppServices = Depends(get_services),
) -> StreamingResponse:
    """Retrieve grounded excerpts and stream an answer via Server-Sent Events (SSE)."""
    rate_limiter.check(f"chat:{current_user.id}", max_requests=30, window_seconds=60)

    chunk_size = payload.chunk_size or settings.default_chunk_size
    provider_name = payload.llm_provider or settings.llm_provider
    is_external = provider_name == "gemini"

    # Ensure or create conversation owned by the current user.
    now = utc_now().isoformat()
    with get_connection(settings.sqlite_path) as conn:
        if payload.conversation_id:
            conv = conn.execute(
                "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
                (payload.conversation_id, current_user.id),
            ).fetchone()
            if conv is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
            conversation_id = conv["id"]
        else:
            conversation_id = str(uuid.uuid4())
            title = payload.question.strip()[:60]
            conn.execute(
                "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conversation_id, current_user.id, title, now, now),
            )

        conn.execute(
            """
            INSERT INTO messages (id, conversation_id, user_id, role, content, created_at)
            VALUES (?, ?, ?, 'user', ?, ?)
            """,
            (str(uuid.uuid4()), conversation_id, current_user.id, payload.question.strip(), now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        conn.commit()

    def event_stream() -> Iterator[str]:
        t0 = time.perf_counter()
        yield _sse_event(
            "meta",
            {
                "conversation_id": conversation_id,
                "retriever": payload.retriever,
                "chunk_size": chunk_size,
                "llm_provider": provider_name,
                "is_external_llm": is_external,
            },
        )

        # Retrieval stage.
        try:
            retriever = services.get_retriever(payload.retriever)
            hits = retriever.retrieve(
                query=payload.question,
                user_id=current_user.id,
                chunk_size_config=chunk_size,
                top_k=payload.top_k,
            )
        except Exception as exc:
            logger.warning("retrieval_failed", extra={"retriever": payload.retriever, "error_type": type(exc).__name__})
            yield _sse_event(
                "error",
                {"message": f"Retrieval failed ({payload.retriever}): {exc}"},
            )
            return

        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        yield _sse_event("sources", {"sources": build_source_preview(hits), "retrieval_latency_ms": retrieval_ms})

        if not hits:
            full_answer = REFUSAL_TEXT
            yield _sse_event("token", {"text": full_answer})
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            _persist_assistant_message(
                settings,
                conversation_id,
                current_user.id,
                full_answer,
                [],
                payload.retriever,
                provider_name,
                total_ms,
            )
            yield _sse_event(
                "done",
                {
                    "answer": full_answer,
                    "refused": True,
                    "citations": [],
                    "invalid_citations": [],
                    "latency_ms": total_ms,
                },
            )
            return

        prompt = build_grounded_prompt(payload.question, hits)
        chunks_out: list[str] = []
        try:
            llm_client = services.get_llm_client(provider_override=provider_name)
            for token in llm_client.stream_generate(SYSTEM_PROMPT, prompt):
                chunks_out.append(token)
                yield _sse_event("token", {"text": token})
        except LLMProviderError as exc:
            logger.warning("llm_failed", extra={"provider": provider_name, "error_type": type(exc).__name__})
            yield _sse_event("error", {"message": str(exc)})
            return

        full_answer = "".join(chunks_out).strip()
        refused = is_refusal_response(full_answer)
        verified, invalid = extract_verified_citations(full_answer, hits)
        serialized_citations = [asdict(c) for c in verified]
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        _persist_assistant_message(
            settings,
            conversation_id,
            current_user.id,
            full_answer,
            serialized_citations,
            payload.retriever,
            provider_name,
            total_ms,
        )

        # Privacy-safe log: counts and latency only, never question/answer text.
        logger.info(
            "chat_completed",
            extra={
                "user_id": current_user.id,
                "retriever": payload.retriever,
                "provider": provider_name,
                "hits": len(hits),
                "citations": len(verified),
                "invalid_citations": len(invalid),
                "refused": refused,
                "latency_ms": total_ms,
            },
        )
        yield _sse_event(
            "done",
            {
                "answer": full_answer,
                "refused": refused,
                "citations": serialized_citations,
                "invalid_citations": invalid,
                "latency_ms": total_ms,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _persist_assistant_message(
    settings: Settings,
    conversation_id: str,
    user_id: str,
    content: str,
    citations: list[dict[str, Any]],
    retriever_name: str,
    llm_provider: str,
    latency_ms: float,
) -> None:
    now = utc_now().isoformat()
    with get_connection(settings.sqlite_path) as conn:
        conn.execute(
            """
            INSERT INTO messages (
                id, conversation_id, user_id, role, content, citations_json,
                retriever_name, llm_provider, latency_ms, created_at
            ) VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                conversation_id,
                user_id,
                content,
                json.dumps(citations),
                retriever_name,
                llm_provider,
                latency_ms,
                now,
            ),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        conn.commit()

"""Evaluation CSV template, benchmark execution, and results history routes."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status

from app.config import Settings, get_settings
from app.db import get_db
from app.evaluation.dataset import DatasetValidationError, EVAL_CSV_TEMPLATE, parse_eval_csv
from app.evaluation.runner import evaluate_retriever
from app.logging_config import get_logger
from app.security.auth import AuthenticatedUser, get_current_user, utc_now
from app.security.rate_limit import rate_limiter
from app.services import AppServices

_MAX_EVAL_CSV_BYTES = 2 * 1024 * 1024  # 2 MiB
_MAX_EVAL_QUESTIONS = 500

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
logger = get_logger("api.evaluation")


def get_services(request: Request) -> AppServices:
    """Resolve the shared AppServices attached to `app.state`."""
    return request.app.state.services


@router.get("/template")
def download_csv_template() -> Response:
    """Download a starter evaluation CSV with the exact required columns."""
    return Response(
        content=EVAL_CSV_TEMPLATE,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="studyrag_eval_template.csv"'},
    )


@router.post("/run")
async def run_evaluation(
    file: UploadFile = File(...),
    retrievers: str = Form(default="bm25"),
    chunk_size: int | None = Form(default=None),
    include_llm: bool = Form(default=False),
    llm_provider: str | None = Form(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
    settings: Settings = Depends(get_settings),
    services: AppServices = Depends(get_services),
) -> list[dict[str, Any]]:
    """Run real evaluation against an uploaded CSV and persist results to SQLite."""
    rate_limiter.check(f"eval:{current_user.id}", max_requests=10, window_seconds=60)

    raw = await file.read(_MAX_EVAL_CSV_BYTES + 1)
    if len(raw) > _MAX_EVAL_CSV_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Evaluation CSV exceeds the 2 MB size limit.",
        )
    try:
        csv_text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Evaluation CSV must be UTF-8 encoded.",
        ) from exc

    try:
        questions = parse_eval_csv(csv_text)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if len(questions) > _MAX_EVAL_QUESTIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Evaluation CSV has {len(questions)} rows (max {_MAX_EVAL_QUESTIONS}).",
        )

    retriever_names = [r.strip() for r in retrievers.split(",") if r.strip()]
    if not retriever_names:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Select at least one retriever.")

    effective_chunk_size = chunk_size or settings.default_chunk_size
    if not (64 <= effective_chunk_size <= 4000):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chunk_size must be between 64 and 4000 tokens.",
        )
    dataset_name = (file.filename or "evaluation.csv").strip()[:120]
    llm_client = services.get_llm_client(provider_override=llm_provider) if include_llm else None

    saved_runs: list[dict[str, Any]] = []
    for name in retriever_names:
        try:
            retriever = services.get_retriever(name)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

        result = evaluate_retriever(
            retriever=retriever,
            questions=questions,
            user_id=current_user.id,
            chunk_size_config=effective_chunk_size,
            top_k=5,
            llm_client=llm_client,
        )

        run_id = str(uuid.uuid4())
        created_at = utc_now().isoformat()
        conn.execute(
            """
            INSERT INTO eval_runs (
                id, user_id, dataset_name, retriever_name, chunk_size_config,
                metrics_json, per_question_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                current_user.id,
                dataset_name,
                name,
                effective_chunk_size,
                json.dumps(result["metrics"]),
                json.dumps(result["per_question"]),
                created_at,
            ),
        )
        saved_runs.append(
            {
                "id": run_id,
                "dataset_name": dataset_name,
                "retriever_name": name,
                "chunk_size_config": effective_chunk_size,
                "metrics": result["metrics"],
                "per_question": result["per_question"],
                "created_at": created_at,
            }
        )

    conn.commit()
    logger.info(
        "evaluation_completed",
        extra={
            "user_id": current_user.id,
            "runs": len(saved_runs),
            "questions": len(questions),
            "include_llm": include_llm,
        },
    )
    return saved_runs


@router.get("/runs")
def list_eval_runs(
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return all evaluation runs belonging to the current user."""
    rows = conn.execute(
        """
        SELECT id, dataset_name, retriever_name, chunk_size_config,
               metrics_json, per_question_json, created_at
        FROM eval_runs
        WHERE user_id = ?
        ORDER BY created_at DESC
        """,
        (current_user.id,),
    ).fetchall()

    results = []
    for row in rows:
        results.append(
            {
                "id": row["id"],
                "dataset_name": row["dataset_name"],
                "retriever_name": row["retriever_name"],
                "chunk_size_config": int(row["chunk_size_config"]),
                "metrics": json.loads(row["metrics_json"]),
                "per_question": json.loads(row["per_question_json"]),
                "created_at": row["created_at"],
            }
        )
    return results


@router.delete("/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
def delete_eval_run(
    run_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db),
) -> Response:
    """Delete an evaluation run owned by the current user."""
    cur = conn.execute(
        "DELETE FROM eval_runs WHERE id = ? AND user_id = ?",
        (run_id, current_user.id),
    )
    conn.commit()
    if cur.rowcount == 0:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)

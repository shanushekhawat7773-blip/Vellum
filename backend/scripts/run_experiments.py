"""CLI script to run real chunk-size experiments (250, 500, 1000 tokens) and save tables/charts.

Usage:
    python scripts/run_experiments.py --pdf-dir path/to/pdfs --eval-csv path/to/eval.csv --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import uuid
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.db import get_connection, init_db
from app.evaluation.dataset import parse_eval_csv
from app.evaluation.runner import evaluate_retriever
from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_parser import parse_pdf
from app.ingestion.token_limits import get_model_token_limit
from app.security.auth import utc_now
from app.services import build_services


def _save_charts(rows: list[dict], out_dir: Path) -> None:
    """Save clean grouped bar charts comparing Recall@5 and MRR across chunk sizes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chunk_sizes = sorted({r["chunk_size"] for r in rows})
    retrievers = list(dict.fromkeys(r["retriever"] for r in rows))

    for metric_key, title, filename in (
        ("recall_at_5", "Recall@5 by Retriever and Chunk Size", "recall_at_5.png"),
        ("mrr", "MRR by Retriever and Chunk Size", "mrr.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        width = 0.8 / max(1, len(retrievers))
        xs = list(range(len(chunk_sizes)))

        for i, ret in enumerate(retrievers):
            vals = []
            for cs in chunk_sizes:
                match = next((r for r in rows if r["retriever"] == ret and r["chunk_size"] == cs), None)
                vals.append(match[metric_key] if match and match[metric_key] is not None else 0.0)
            positions = [x + (i - (len(retrievers) - 1) / 2) * width for x in xs]
            ax.bar(positions, vals, width=width, label=ret)

        ax.set_xticks(xs)
        ax.set_xticklabels([f"{cs} tok" for cs in chunk_sizes])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(title.split(" by ")[0])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=150)
        plt.close(fig)


def run_experiments(
    pdf_dir: Path,
    eval_csv: Path,
    out_dir: Path,
    chunk_sizes: list[int],
    retriever_names: list[str],
    include_llm: bool = False,
) -> list[dict]:
    """Ingest real PDFs at each chunk size and measure actual retrieval metrics."""
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise SystemExit(f"No PDF files found in {pdf_dir}")

    questions = parse_eval_csv(eval_csv.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    full_report: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(data_dir=Path(tmp) / "data", environment="test")
        settings.ensure_data_dirs()
        init_db(settings.sqlite_path)
        services = build_services(settings)
        user_id = "experiment-user"
        now = utc_now().isoformat()

        with get_connection(settings.sqlite_path) as conn:
            conn.execute(
                "INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user_id, "experiment@local", "not-used", now),
            )
            conn.commit()

        embed_limit = get_model_token_limit(settings.embedding_model)
        rerank_limit = get_model_token_limit(settings.reranker_model)

        for cs in chunk_sizes:
            total_chunks = 0
            truncated_embed = 0
            for pdf_path in pdf_files:
                parsed = parse_pdf(pdf_path, max_pages=settings.max_pdf_pages)
                if parsed.is_likely_scanned:
                    print(f"[WARN] Skipping scanned PDF: {pdf_path.name}")
                    continue

                doc_id = str(uuid.uuid4())
                chunk_result = chunk_pages(
                    pages=parsed.pages,
                    chunk_size=cs,
                    overlap_ratio=settings.default_chunk_overlap_ratio,
                    embed_model=settings.embedding_model,
                    embed_limit=embed_limit,
                    rerank_model=settings.reranker_model,
                    rerank_limit=rerank_limit,
                )
                total_chunks += chunk_result.total_chunks
                truncated_embed += chunk_result.truncated_embed_count

                for warning in chunk_result.warnings:
                    print(f"[WARN][cs={cs}][{pdf_path.name}] {warning}")

                with get_connection(settings.sqlite_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO documents (
                            id, user_id, filename, storage_path, size_bytes, page_count,
                            sha256, status, chunk_size_config, total_chunks, truncated_chunks, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            user_id,
                            pdf_path.name,
                            str(pdf_path),
                            pdf_path.stat().st_size,
                            parsed.page_count,
                            "experiment",
                            cs,
                            chunk_result.total_chunks,
                            chunk_result.truncated_embed_count,
                            now,
                        ),
                    )
                    records = []
                    for c in chunk_result.chunks:
                        cid = str(uuid.uuid4())
                        conn.execute(
                            """
                            INSERT INTO chunks (
                                id, doc_id, user_id, page_number, chunk_index, chunk_size_config,
                                text, char_start, char_end, token_count, truncated_embed, truncated_rerank, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                cid,
                                doc_id,
                                user_id,
                                c.page_number,
                                c.chunk_index,
                                cs,
                                c.text,
                                c.char_start,
                                c.char_end,
                                c.token_count,
                                int(c.truncated_embed),
                                int(c.truncated_rerank),
                                now,
                            ),
                        )
                        records.append(
                            {
                                "chunk_id": cid,
                                "doc_id": doc_id,
                                "filename": pdf_path.name,
                                "page_number": c.page_number,
                                "text": c.text,
                                "char_start": c.char_start,
                                "char_end": c.char_end,
                            }
                        )
                    conn.commit()

                if any(r in retriever_names for r in ("dense", "hybrid_rrf", "hybrid_rerank")):
                    services.vector_store.upsert_chunks(user_id=user_id, chunk_size_config=cs, records=records)

            services.bm25.invalidate(user_id=user_id, chunk_size_config=cs)
            llm_client = services.get_llm_client() if include_llm else None

            for ret_name in retriever_names:
                retriever = services.get_retriever(ret_name)
                result = evaluate_retriever(
                    retriever=retriever,
                    questions=questions,
                    user_id=user_id,
                    chunk_size_config=cs,
                    top_k=5,
                    llm_client=llm_client,
                )
                metrics = result["metrics"]
                row = {
                    "chunk_size": cs,
                    "retriever": ret_name,
                    "total_chunks": total_chunks,
                    "truncated_embed_chunks": truncated_embed,
                    "recall_at_5": metrics["recall_at_5"],
                    "mrr": metrics["mrr"],
                    "refusal_accuracy": metrics["refusal_accuracy"],
                    "citation_accuracy": metrics["citation_accuracy"],
                    "retrieval_p50_ms": metrics["latency_retrieval_p50_ms"],
                    "retrieval_p95_ms": metrics["latency_retrieval_p95_ms"],
                }
                summary_rows.append(row)
                full_report.append(result)
                print(
                    f"[RESULT] cs={cs:4d} | {ret_name:13s} | Recall@5={row['recall_at_5']} | "
                    f"MRR={row['mrr']} | p50={row['retrieval_p50_ms']}ms | trunc={truncated_embed}/{total_chunks}"
                )

    csv_path = out_dir / "experiment_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = out_dir / "experiment_details.json"
    json_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    _save_charts(summary_rows, out_dir)
    print(f"Saved real experiment outputs to {out_dir}")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StudyRAG chunk-size experiments.")
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--chunk-sizes", type=str, default="250,500,1000")
    parser.add_argument("--retrievers", type=str, default="bm25,dense,hybrid_rrf,hybrid_rerank")
    parser.add_argument("--with-llm", action="store_true")
    args = parser.parse_args()

    chunk_sizes = [int(x.strip()) for x in args.chunk_sizes.split(",") if x.strip()]
    retrievers = [x.strip() for x in args.retrievers.split(",") if x.strip()]
    run_experiments(
        pdf_dir=args.pdf_dir,
        eval_csv=args.eval_csv,
        out_dir=args.out,
        chunk_sizes=chunk_sizes,
        retriever_names=retrievers,
        include_llm=args.with_llm,
    )


if __name__ == "__main__":
    main()

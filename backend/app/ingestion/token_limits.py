"""Model token-limit registry, token counting, and truncation checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Known maximum sequence lengths (tokens) for common retrieval models.
MODEL_TOKEN_LIMITS: dict[str, int] = {
    "sentence-transformers/all-MiniLM-L6-v2": 256,
    "all-MiniLM-L6-v2": 256,
    "sentence-transformers/all-mpnet-base-v2": 384,
    "BAAI/bge-small-en-v1.5": 512,
    "BAAI/bge-base-en-v1.5": 512,
    "BAAI/bge-large-en-v1.5": 512,
    "cross-encoder/ms-marco-MiniLM-L-6-v2": 512,
    "cross-encoder/ms-marco-MiniLM-L-12-v2": 512,
}

_TOKEN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class TruncationReport:
    """Result of checking a chunk length against embedding and reranker limits."""

    token_count: int
    embed_limit: int
    rerank_limit: int
    rerank_effective_limit: int
    truncated_embed: bool
    truncated_rerank: bool
    is_exact_count: bool


def get_model_token_limit(model_name: str, tokenizer: Any | None = None) -> int:
    """Return the effective max token length for an embedding or reranker model.

    Prefers a real tokenizer's `model_max_length` when available and finite
    (HuggingFace sometimes uses sentinel values like 1e30).
    """
    if tokenizer is not None:
        max_len = getattr(tokenizer, "model_max_length", None)
        if isinstance(max_len, int) and 0 < max_len < 100_000:
            return max_len

    if model_name in MODEL_TOKEN_LIMITS:
        return MODEL_TOKEN_LIMITS[model_name]

    short = model_name.split("/")[-1]
    if short in MODEL_TOKEN_LIMITS:
        return MODEL_TOKEN_LIMITS[short]

    return 512


def count_tokens(text: str, tokenizer: Any | None = None) -> tuple[int, bool]:
    """Count tokens in `text`.

    Returns `(count, is_exact)`. Uses the model's tokenizer when supplied;
    otherwise falls back to a conservative whitespace/subword estimate so tests
    and environments without downloaded HF weights still report warnings.
    """
    if not text or not text.strip():
        return 0, tokenizer is not None

    if tokenizer is not None:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        return len(encoded), True

    # Conservative subword estimate (~1.3 tokens per whitespace-delimited word).
    words = _TOKEN_RE.findall(text)
    return max(1, round(len(words) * 1.3)), False


def check_chunk_truncation(
    token_count: int,
    embed_limit: int,
    rerank_limit: int,
    query_reserve_tokens: int = 64,
    is_exact_count: bool = False,
) -> TruncationReport:
    """Check whether a chunk exceeds the embedding or cross-encoder input limit."""
    effective_rerank = max(1, rerank_limit - query_reserve_tokens)
    return TruncationReport(
        token_count=token_count,
        embed_limit=embed_limit,
        rerank_limit=rerank_limit,
        rerank_effective_limit=effective_rerank,
        truncated_embed=token_count > embed_limit,
        truncated_rerank=token_count > effective_rerank,
        is_exact_count=is_exact_count,
    )


def build_truncation_warnings(
    chunk_size: int,
    embed_model: str,
    embed_limit: int,
    rerank_model: str,
    rerank_limit: int,
    truncated_embed_count: int,
    truncated_rerank_count: int,
    total_chunks: int,
    query_reserve_tokens: int = 64,
) -> list[str]:
    """Build clear human-readable warnings when chunks exceed model limits."""
    warnings: list[str] = []
    if truncated_embed_count > 0 or chunk_size > embed_limit:
        warnings.append(
            f"Embedding model '{embed_model}' caps at {embed_limit} tokens; "
            f"{truncated_embed_count}/{total_chunks} chunks (config={chunk_size}) exceed this limit and will be truncated."
        )
    effective_rerank = max(1, rerank_limit - query_reserve_tokens)
    if truncated_rerank_count > 0 or chunk_size > effective_rerank:
        warnings.append(
            f"Reranker '{rerank_model}' caps at {rerank_limit} tokens (~{effective_rerank} after reserving "
            f"{query_reserve_tokens} query tokens); {truncated_rerank_count}/{total_chunks} chunks exceed this limit."
        )
    return warnings

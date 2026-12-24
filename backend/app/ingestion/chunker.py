"""Token-aware sliding-window chunking that preserves exact page character offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.ingestion.pdf_parser import ExtractedPage
from app.ingestion.token_limits import (
    build_truncation_warnings,
    check_chunk_truncation,
)

# Matches non-whitespace spans so every unit carries exact (start, end) char offsets.
_SPAN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class TextChunk:
    """A single chunk extracted from one page with exact offsets for citation highlighting."""

    page_number: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    token_count: int
    truncated_embed: bool
    truncated_rerank: bool


@dataclass(frozen=True)
class ChunkingResult:
    """All chunks produced for a document plus truncation metadata and warnings."""

    chunks: list[TextChunk]
    chunk_size: int
    overlap_tokens: int
    total_chunks: int
    truncated_embed_count: int
    truncated_rerank_count: int
    warnings: list[str]
    is_exact_token_count: bool


def _word_token_spans(text: str, tokenizer: Any | None = None) -> list[tuple[int, int, int]]:
    """Return `(char_start, char_end, token_weight)` tuples for each word span.

    Keeping char spans anchored to the original page text guarantees that
    highlighting `page_text[char_start:char_end]` in the UI matches verbatim.
    """
    spans: list[tuple[int, int, int]] = []
    for match in _SPAN_RE.finditer(text):
        word = match.group(0)
        if tokenizer is not None:
            weight = max(1, len(tokenizer.encode(word, add_special_tokens=False)))
        else:
            # Matches the ~1.3 tokens/word conservative estimate.
            weight = 1 if len(word) <= 6 else 2 if len(word) <= 12 else 3
        spans.append((match.start(), match.end(), weight))
    return spans


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = 500,
    overlap_ratio: float = 0.15,
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    embed_limit: int = 256,
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_limit: int = 512,
    tokenizer: Any | None = None,
    query_reserve_tokens: int = 64,
) -> ChunkingResult:
    """Chunk extracted PDF pages using a token-budgeted sliding window with overlap."""
    if chunk_size < 16:
        raise ValueError("chunk_size must be at least 16 tokens.")
    if not (0.0 <= overlap_ratio < 0.8):
        raise ValueError("overlap_ratio must be between 0.0 and 0.8.")

    overlap_tokens = int(round(chunk_size * overlap_ratio))
    chunks: list[TextChunk] = []
    truncated_embed_count = 0
    truncated_rerank_count = 0
    chunk_index = 0
    is_exact = tokenizer is not None

    for page in pages:
        if not page.text.strip():
            continue

        spans = _word_token_spans(page.text, tokenizer=tokenizer)
        if not spans:
            continue

        start_idx = 0
        while start_idx < len(spans):
            running_tokens = 0
            end_idx = start_idx

            while end_idx < len(spans):
                word_tokens = spans[end_idx][2]
                if end_idx > start_idx and running_tokens + word_tokens > chunk_size:
                    break
                running_tokens += word_tokens
                end_idx += 1

            char_start = spans[start_idx][0]
            char_end = spans[end_idx - 1][1]
            chunk_text = page.text[char_start:char_end]

            if tokenizer is not None:
                actual_tokens, exact_flag = count_tokens(chunk_text, tokenizer=tokenizer)
            else:
                actual_tokens, exact_flag = running_tokens, False
            is_exact = is_exact and exact_flag
            report = check_chunk_truncation(
                token_count=actual_tokens,
                embed_limit=embed_limit,
                rerank_limit=rerank_limit,
                query_reserve_tokens=query_reserve_tokens,
                is_exact_count=exact_flag,
            )

            if report.truncated_embed:
                truncated_embed_count += 1
            if report.truncated_rerank:
                truncated_rerank_count += 1

            chunks.append(
                TextChunk(
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    char_start=char_start,
                    char_end=char_end,
                    token_count=actual_tokens,
                    truncated_embed=report.truncated_embed,
                    truncated_rerank=report.truncated_rerank,
                )
            )
            chunk_index += 1

            if end_idx >= len(spans):
                break

            # Walk backward from end_idx to preserve approximately `overlap_tokens`.
            back_tokens = 0
            next_start = end_idx
            while next_start > start_idx + 1 and back_tokens < overlap_tokens:
                next_start -= 1
                back_tokens += spans[next_start][2]

            # Guarantee forward progress even for unusually long tokens.
            start_idx = max(start_idx + 1, next_start)

    warnings = build_truncation_warnings(
        chunk_size=chunk_size,
        embed_model=embed_model,
        embed_limit=embed_limit,
        rerank_model=rerank_model,
        rerank_limit=rerank_limit,
        truncated_embed_count=truncated_embed_count,
        truncated_rerank_count=truncated_rerank_count,
        total_chunks=len(chunks),
        query_reserve_tokens=query_reserve_tokens,
    )

    return ChunkingResult(
        chunks=chunks,
        chunk_size=chunk_size,
        overlap_tokens=overlap_tokens,
        total_chunks=len(chunks),
        truncated_embed_count=truncated_embed_count,
        truncated_rerank_count=truncated_rerank_count,
        warnings=warnings,
        is_exact_token_count=is_exact,
    )

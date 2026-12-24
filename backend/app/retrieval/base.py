"""Shared abstract interface and result type for all StudyRAG retrievers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """Standardized retrieval result returned by every retriever."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    char_start: int
    char_end: int
    score: float
    retriever_name: str


class BaseRetriever(ABC):
    """Common interface implemented by BM25, Dense, Hybrid RRF, and Reranked retrievers."""

    name: str

    @abstractmethod
    def retrieve(
        self,
        query: str,
        user_id: str,
        chunk_size_config: int,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` ranked chunks scoped strictly to `user_id`."""

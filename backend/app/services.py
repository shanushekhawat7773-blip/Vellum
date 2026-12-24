"""Shared application services container (lazy-loaded retrievers, vector store, LLM)."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.llm.base import BaseLLMClient
from app.llm.gemini import GeminiClient
from app.llm.ollama import OllamaClient
from app.retrieval.base import BaseRetriever
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.dense import (
    ChromaVectorStore,
    DenseRetriever,
    SentenceTransformerEmbedder,
)
from app.retrieval.hybrid_rrf import HybridRRFRetriever
from app.retrieval.reranker import HybridRerankRetriever, SentenceTransformerCrossEncoder


@dataclass
class AppServices:
    """Holds reusable retrieval and LLM service instances for one app instance."""

    settings: Settings
    bm25: BM25Retriever
    vector_store: ChromaVectorStore
    dense: DenseRetriever
    hybrid_rrf: HybridRRFRetriever
    hybrid_rerank: HybridRerankRetriever
    embedder: SentenceTransformerEmbedder
    cross_encoder: SentenceTransformerCrossEncoder

    def get_retriever(self, name: str) -> BaseRetriever:
        """Look up one of the four retrievers by canonical name."""
        mapping: dict[str, BaseRetriever] = {
            "bm25": self.bm25,
            "dense": self.dense,
            "hybrid_rrf": self.hybrid_rrf,
            "hybrid_rerank": self.hybrid_rerank,
        }
        if name not in mapping:
            raise ValueError(
                f"Unknown retriever '{name}'. Expected one of: {', '.join(mapping.keys())}."
            )
        return mapping[name]

    def available_retrievers(self) -> list[str]:
        """Return all registered retriever names."""
        return ["bm25", "dense", "hybrid_rrf", "hybrid_rerank"]

    def get_llm_client(self, provider_override: str | None = None) -> BaseLLMClient:
        """Instantiate the active swappable LLM client (`gemini` or `ollama`)."""
        provider = (provider_override or self.settings.llm_provider).lower()
        if provider == "gemini":
            return GeminiClient(
                api_key=self.settings.gemini_api_key,
                model_name=self.settings.gemini_model,
            )
        if provider == "ollama":
            return OllamaClient(
                base_url=self.settings.ollama_base_url,
                model_name=self.settings.ollama_model,
            )
        raise ValueError(f"Unsupported LLM provider '{provider}'. Use 'gemini' or 'ollama'.")


def build_services(settings: Settings) -> AppServices:
    """Construct default production AppServices backed by SQLite + ChromaDB + HF models."""
    bm25 = BM25Retriever(db_path=settings.sqlite_path)
    embedder = SentenceTransformerEmbedder(model_name=settings.embedding_model)
    vector_store = ChromaVectorStore(chroma_dir=settings.chroma_dir, embedder=embedder)
    dense = DenseRetriever(vector_store=vector_store)
    hybrid_rrf = HybridRRFRetriever(bm25_retriever=bm25, dense_retriever=dense)
    cross_encoder = SentenceTransformerCrossEncoder(model_name=settings.reranker_model)
    hybrid_rerank = HybridRerankRetriever(
        hybrid_retriever=hybrid_rrf,
        cross_encoder=cross_encoder,
    )
    return AppServices(
        settings=settings,
        bm25=bm25,
        vector_store=vector_store,
        dense=dense,
        hybrid_rrf=hybrid_rrf,
        hybrid_rerank=hybrid_rerank,
        embedder=embedder,
        cross_encoder=cross_encoder,
    )

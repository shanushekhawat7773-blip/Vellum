"""Dense semantic retriever backed by sentence-transformers + ChromaDB.

Each `(user_id, chunk_size_config)` gets its own isolated ChromaDB collection
so cross-user vector leakage is structurally impossible.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol

from app.retrieval.base import BaseRetriever, RetrievedChunk


class EmbeddingModelProtocol(Protocol):
    """Minimal protocol enabling clean dependency injection in tests."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        """Encode a batch of strings into float vectors."""


def collection_name_for(user_id: str, chunk_size_config: int) -> str:
    """Build a valid, collision-resistant ChromaDB collection name for one tenant."""
    user_digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^a-z0-9_-]", "", user_digest)
    return f"u_{safe}_cs{chunk_size_config}"


class SentenceTransformerEmbedder:
    """Lazy wrapper around `sentence_transformers.SentenceTransformer`."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def tokenizer(self):
        """Return the underlying HuggingFace tokenizer if the model is loaded."""
        return getattr(self._load(), "tokenizer", None)

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        """Encode texts into normalized dense vectors."""
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=normalize_embeddings)
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]


class ChromaVectorStore:
    """Persistent ChromaDB client wrapper enforcing per-user collections."""

    def __init__(self, chroma_dir: Path, embedder: EmbeddingModelProtocol) -> None:
        self._chroma_dir = chroma_dir
        self._embedder = embedder
        self._client = None

    def _get_client(self):
        if self._client is None:
            import chromadb

            self._chroma_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._chroma_dir))
        return self._client

    def upsert_chunks(
        self,
        user_id: str,
        chunk_size_config: int,
        records: list[dict],
    ) -> None:
        """Embed and upsert chunk records into the user's isolated collection."""
        if not records:
            return
        client = self._get_client()
        collection = client.get_or_create_collection(
            name=collection_name_for(user_id, chunk_size_config),
            metadata={"hnsw:space": "cosine"},
        )
        texts = [rec["text"] for rec in records]
        embeddings = self._embedder.encode(texts, normalize_embeddings=True)
        collection.upsert(
            ids=[rec["chunk_id"] for rec in records],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "user_id": user_id,
                    "doc_id": rec["doc_id"],
                    "filename": rec["filename"],
                    "page_number": int(rec["page_number"]),
                    "char_start": int(rec["char_start"]),
                    "char_end": int(rec["char_end"]),
                }
                for rec in records
            ],
        )

    def delete_document(self, user_id: str, doc_id: str, chunk_size_configs: list[int]) -> None:
        """Remove all vectors belonging to `doc_id` across the user's collections."""
        client = self._get_client()
        for cs in chunk_size_configs:
            name = collection_name_for(user_id, cs)
            try:
                collection = client.get_collection(name=name)
            except Exception:
                continue
            collection.delete(where={"doc_id": doc_id})

    def query(
        self,
        user_id: str,
        chunk_size_config: int,
        query_text: str,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Query the user's isolated collection and return cosine-similarity-scored chunks."""
        client = self._get_client()
        name = collection_name_for(user_id, chunk_size_config)
        try:
            collection = client.get_collection(name=name)
        except Exception:
            return []

        count = collection.count()
        if count == 0:
            return []

        query_embedding = self._embedder.encode([query_text], normalize_embeddings=True)[0]
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
            # Defense in depth: verify metadata owner matches requested user_id.
            if meta.get("user_id") != user_id:
                continue
            similarity = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta["doc_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    text=str(text),
                    char_start=int(meta["char_start"]),
                    char_end=int(meta["char_end"]),
                    score=similarity,
                    retriever_name="dense",
                )
            )
        return results


class DenseRetriever(BaseRetriever):
    """Dense vector retriever delegating to a tenant-isolated vector store."""

    name = "dense"

    def __init__(self, vector_store) -> None:
        self._vector_store = vector_store

    def retrieve(
        self,
        query: str,
        user_id: str,
        chunk_size_config: int,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve semantically similar chunks strictly for `user_id`."""
        if not query.strip() or top_k <= 0:
            return []
        return self._vector_store.query(
            user_id=user_id,
            chunk_size_config=chunk_size_config,
            query_text=query,
            top_k=top_k,
        )

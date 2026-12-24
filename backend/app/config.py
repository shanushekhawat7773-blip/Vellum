"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime settings for StudyRAG.

    Values are read from environment variables first, then from the root `.env`
    file if present. Secrets such as `gemini_api_key` are kept out of logs and
    public API responses.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"

    # Storage
    data_dir: Path = Path("data")

    # Sessions & CORS
    session_cookie_name: str = "studyrag_session"
    session_ttl_hours: int = Field(default=168, ge=1, le=720)
    cookie_secure_override: bool | None = Field(default=None, alias="COOKIE_SECURE")
    cors_origins: str = "http://localhost:5173"

    # Upload limits
    max_upload_mb: int = Field(default=20, ge=1, le=200)
    max_pdf_pages: int = Field(default=150, ge=1, le=1000)

    # Retrieval models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Swappable LLM settings
    llm_provider: Literal["gemini", "ollama"] = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # Chunking defaults
    default_chunk_size: int = Field(default=500, ge=64, le=4000)
    default_chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, le=0.5)

    @field_validator("data_dir", mode="before")
    @classmethod
    def resolve_data_dir(cls, value: str | Path) -> Path:
        """Resolve relative data directories against the project root."""
        path = Path(value)
        if not path.is_absolute():
            return PROJECT_ROOT / path
        return path

    @property
    def sqlite_path(self) -> Path:
        """Path to the SQLite database file."""
        return self.data_dir / "studyrag.db"

    @property
    def uploads_dir(self) -> Path:
        """Directory storing per-user uploaded PDFs."""
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        """Directory storing persistent ChromaDB collections."""
        return self.data_dir / "chroma"

    @property
    def cors_origin_list(self) -> list[str]:
        """Comma-separated CORS origins parsed into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def is_external_llm(self) -> bool:
        """Whether the active LLM sends text outside the local machine."""
        return self.llm_provider == "gemini"

    @property
    def cookie_secure(self) -> bool:
        """Send cookies over HTTPS only in production (unless explicitly overridden)."""
        if self.cookie_secure_override is not None:
            return self.cookie_secure_override
        return self.environment == "production"

    @property
    def active_llm_model(self) -> str:
        """Return the active model name without exposing API credentials."""
        return self.gemini_model if self.llm_provider == "gemini" else self.ollama_model

    def ensure_data_dirs(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

"""Application configuration managed via environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, validated application settings loaded from `.env` and environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "AI Document Insight Generator"
    app_env: Literal["development", "testing", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    # File Upload & Storage
    upload_dir: Path = Path("uploads")
    max_file_size_mb: int = Field(default=10, gt=0, le=100)
    allowed_extensions: str = ".pdf,.txt,.docx"

    # Chunking
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    # Local Embeddings
    embedding_provider: Literal["sentence_transformers"] = "sentence_transformers"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # Vector Store (FAISS)
    vector_store_dir: Path = Path("data/faiss_index")

    # Retrieval
    default_top_k: int = Field(default=5, ge=1, le=50)
    max_top_k: int = Field(default=20, ge=1, le=100)

    # LLM Provider
    llm_provider: Literal["openai", "gemini"] = "openai"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=30, ge=5, le=120)

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate logging level."""
        normalized = value.upper()
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in valid_levels:
            raise ValueError(f"log_level must be one of {sorted(valid_levels)}")
        return normalized

    @model_validator(mode="after")
    def validate_relationships(self) -> "Settings":
        """Validate cross-field invariants."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        if self.default_top_k > self.max_top_k:
            raise ValueError("default_top_k must be less than or equal to max_top_k")
        return self

    @property
    def max_file_size_bytes(self) -> int:
        """Return maximum allowed upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @property
    def allowed_extension_set(self) -> set[str]:
        """Return normalized set of allowed lowercase extensions (including leading dot)."""
        extensions: set[str] = set()
        for ext in self.allowed_extensions.split(","):
            cleaned = ext.strip().lower()
            if cleaned:
                extensions.add(cleaned if cleaned.startswith(".") else f".{cleaned}")
        return extensions


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

"""Unit tests for application configuration."""

import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_default_settings_load_cleanly() -> None:
    """Verify default settings satisfy all invariants."""
    settings = Settings(_env_file=None)
    assert settings.app_name == "AI Document Insight Generator"
    assert settings.embedding_provider == "sentence_transformers"
    assert settings.llm_provider in {"openai", "gemini"}
    assert settings.max_file_size_bytes == 10 * 1024 * 1024
    assert settings.allowed_extension_set == {".pdf", ".txt", ".docx"}


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    """Verify invalid chunk overlap >= chunk_size raises ValidationError."""
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(_env_file=None, chunk_size=500, chunk_overlap=500)


def test_invalid_log_level_rejected() -> None:
    """Verify unsupported log level raises ValidationError."""
    with pytest.raises(ValidationError, match="log_level"):
        Settings(_env_file=None, log_level="VERBOSE")


def test_default_top_k_cannot_exceed_max_top_k() -> None:
    """Verify default_top_k > max_top_k raises ValidationError."""
    with pytest.raises(ValidationError, match="default_top_k"):
        Settings(_env_file=None, default_top_k=25, max_top_k=20)

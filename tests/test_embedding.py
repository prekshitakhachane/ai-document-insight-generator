"""Unit tests for Phase 6: embedding service (mocked provider, zero network/model download)."""

import numpy as np
import pytest

from app.core.exceptions import AppError, EmbeddingError
from app.services.embedding_service import EmbeddingService, SentenceTransformerProvider


class FakeSentenceTransformer:
    """Minimal fake matching SentenceTransformer.encode and get_sentence_embedding_dimension."""

    def __init__(self, dim: int = 4, should_fail: bool = False) -> None:
        self._dim = dim
        self._should_fail = should_fail
        self.calls: list[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        if self._should_fail:
            raise RuntimeError("Simulated encoder error")
        self.calls.append(
            {
                "count": len(texts),
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
            }
        )
        return np.ones((len(texts), self._dim), dtype=np.float32) * 0.5


def test_embedding_service_batching_and_normalization() -> None:
    """Verify batch_size and normalize_embeddings=True are forwarded to provider."""
    provider = SentenceTransformerProvider(model_name="all-MiniLM-L6-v2", batch_size=16)
    fake_model = FakeSentenceTransformer(dim=4)
    provider._model = fake_model

    service = EmbeddingService(provider=provider)
    assert service.dimension == 4

    vectors = service.embed_texts(["chunk one", "chunk two"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 4
    assert fake_model.calls[0] == {"count": 2, "batch_size": 16, "normalize_embeddings": True}


def test_embedding_service_empty_inputs() -> None:
    """Empty text list returns [], while empty query raises AppError."""
    provider = SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")
    provider._model = FakeSentenceTransformer(dim=4)
    service = EmbeddingService(provider=provider)

    assert service.embed_texts([]) == []
    with pytest.raises(AppError, match="cannot be empty"):
        service.embed_query("   ")


def test_embedding_provider_failure_wrapped_safely() -> None:
    """Internal encoder errors are wrapped in EmbeddingError without leaking traces."""
    provider = SentenceTransformerProvider(model_name="all-MiniLM-L6-v2")
    provider._model = FakeSentenceTransformer(dim=4, should_fail=True)
    service = EmbeddingService(provider=provider)

    with pytest.raises(EmbeddingError, match="Failed to generate embeddings"):
        service.embed_texts(["test chunk"])

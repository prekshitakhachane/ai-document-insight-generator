"""Configurable embedding generation service using local Sentence Transformers."""

import logging
from typing import Protocol

from app.core.config import Settings
from app.core.exceptions import AppError, EmbeddingError

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for embedding backends."""

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimensionality."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of texts."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for a single query."""
        ...


class SentenceTransformerProvider:
    """Local embedding provider powered by `sentence-transformers`."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._model = None

    def _get_model(self):
        """Lazy-load the SentenceTransformer model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading SentenceTransformer model: %s", self._model_name)
                self._model = SentenceTransformer(self._model_name)
            except Exception as exc:
                logger.exception("Failed to load embedding model %s", self._model_name)
                raise EmbeddingError(
                    f"Could not initialize embedding model '{self._model_name}'."
                ) from exc
        return self._model

    @property
    def dimension(self) -> int:
        """Return embedding vector dimension from the loaded model."""
        model = self._get_model()
        dim = model.get_sentence_embedding_dimension()
        if dim is None:
            raise EmbeddingError("Embedding model did not report a vector dimension.")
        return int(dim)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode texts in batches into L2-normalized float vectors."""
        if not texts:
            return []

        model = self._get_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [vec.tolist() for vec in vectors]
        except Exception as exc:
            logger.exception("Embedding generation failed for %d texts", len(texts))
            raise EmbeddingError("Failed to generate embeddings for document chunks.") from exc

    def embed_query(self, query: str) -> list[float]:
        """Encode a single search query into an L2-normalized float vector."""
        vectors = self.embed_texts([query])
        return vectors[0]


class EmbeddingService:
    """High-level embedding service decoupling business logic from provider details."""

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider

    @classmethod
    def from_settings(cls, settings: Settings) -> "EmbeddingService":
        """Create an EmbeddingService configured from application settings."""
        provider = SentenceTransformerProvider(
            model_name=settings.embedding_model,
            batch_size=settings.embedding_batch_size,
        )
        return cls(provider=provider)

    @property
    def dimension(self) -> int:
        """Return vector dimension of the configured embedding provider."""
        return self._provider.dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of non-empty texts."""
        if not texts:
            return []
        return self._provider.embed_texts(texts)

    def embed_query(self, query: str) -> list[float]:
        """Validate and embed a user query."""
        cleaned = query.strip()
        if not cleaned:
            raise AppError("Query text cannot be empty.", status_code=400)
        return self._provider.embed_query(cleaned)

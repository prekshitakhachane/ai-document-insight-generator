"""Semantic retrieval service coordinating query embedding and FAISS search."""

import logging

from app.core.config import Settings
from app.core.exceptions import AppError
from app.models.schemas import SourceReference
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.vector_store.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)


class RetrievalService:
    """Retrieves relevant document chunks with strict document filtering."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        document_service: DocumentService,
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._document_service = document_service

    def search(
        self,
        query: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
    ) -> list[SourceReference]:
        """Embed a query and return the top-k matching source references."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise AppError("Search query cannot be empty.", status_code=400)

        k = top_k if top_k is not None else self._settings.default_top_k
        if k < 1 or k > self._settings.max_top_k:
            raise AppError(
                f"top_k must be between 1 and {self._settings.max_top_k}.",
                status_code=400,
            )

        if document_ids is not None:
            for doc_id in document_ids:
                self._document_service.get_document(doc_id)

        query_embedding = self._embedding_service.embed_query(cleaned_query)
        retrieved = self._vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
            document_ids=document_ids,
        )

        sources = [
            SourceReference(
                document_id=item.chunk.document_id,
                filename=item.chunk.filename,
                page_number=item.chunk.page_number,
                chunk_index=item.chunk.chunk_index,
                score=round(item.score, 4),
                excerpt=item.chunk.text,
            )
            for item in retrieved
        ]
        logger.info("Retrieved %d source(s) for query", len(sources))
        return sources

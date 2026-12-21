"""Dependency wiring for FastAPI route handlers."""

from functools import lru_cache

from app.core.config import Settings, get_settings
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.extraction_service import ExtractionService
from app.services.rag_service import LLMProvider, RAGService, create_llm_provider
from app.services.retrieval_service import RetrievalService
from app.services.session_service import SessionService
from app.vector_store.vector_store_service import VectorStoreService


class AppContainer:
    """Holds initialized application services for dependency injection."""

    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService | None = None,
        llm_provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.document_service = DocumentService(settings=settings)
        self.extraction_service = ExtractionService()
        self.chunking_service = ChunkingService(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embedding_service = embedding_service or EmbeddingService.from_settings(settings)
        self.vector_store = VectorStoreService(store_dir=settings.vector_store_dir)
        self.retrieval_service = RetrievalService(
            settings=settings,
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
            document_service=self.document_service,
        )
        self.session_service = SessionService(
            sessions_path=settings.vector_store_dir.parent / "sessions.json"
        )
        self.llm_provider = llm_provider or create_llm_provider(settings)
        self.rag_service = RAGService(
            retrieval_service=self.retrieval_service,
            llm_provider=self.llm_provider,
            session_service=self.session_service,
        )


@lru_cache
def get_container() -> AppContainer:
    """Return cached singleton AppContainer for the running application."""
    return AppContainer(settings=get_settings())

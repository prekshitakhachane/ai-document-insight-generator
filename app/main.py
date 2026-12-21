"""FastAPI application entrypoint and global exception handling."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.chat_routes import router as chat_router
from app.api.document_routes import router as document_router
from app.core.config import get_settings
from app.core.exceptions import AppError

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="RAG-based Document Question-Answering API with FAISS, Sentence Transformers, and OpenAI/Gemini.",
    )

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected internal error occurred."},
        )

    @app.get("/health", tags=["Health"])
    def health_check() -> dict[str, str]:
        """Return service health status."""
        return {"status": "ok", "app": settings.app_name}

    app.include_router(document_router)
    app.include_router(chat_router)
    return app


app = create_app()

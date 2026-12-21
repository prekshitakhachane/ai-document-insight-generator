"""Document upload, listing, inspection, and deletion endpoints."""

import logging

from fastapi import APIRouter, Depends, File, UploadFile

from app.core.dependencies import AppContainer, get_container
from app.core.exceptions import AppError
from app.models.schemas import (
    DocumentListResponse,
    DocumentMetadata,
    DocumentStatus,
    DocumentUploadResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    container: AppContainer = Depends(get_container),
) -> DocumentUploadResponse:
    """Upload, extract, clean, chunk, embed, and index a supported document."""
    content = await file.read()
    metadata = container.document_service.store_upload(file.filename, content)

    try:
        container.document_service.update_status(metadata.document_id, DocumentStatus.PROCESSING)
        pages = container.extraction_service.extract(metadata)
        chunks = container.chunking_service.chunk_pages(pages)
        embeddings = container.embedding_service.embed_texts([c.text for c in chunks])
        container.vector_store.add_chunks(chunks, embeddings)
        updated = container.document_service.update_status(
            metadata.document_id,
            DocumentStatus.PROCESSED,
            chunk_count=len(chunks),
        )
    except AppError as exc:
        container.document_service.update_status(
            metadata.document_id,
            DocumentStatus.FAILED,
            error_message=exc.message,
        )
        raise
    except Exception:
        logger.exception("Unexpected error processing document %s", metadata.document_id)
        container.document_service.update_status(
            metadata.document_id,
            DocumentStatus.FAILED,
            error_message="Unexpected processing error.",
        )
        raise

    return DocumentUploadResponse(
        document_id=updated.document_id,
        filename=updated.filename,
        file_size_bytes=updated.file_size_bytes,
        status=updated.status,
        chunk_count=updated.chunk_count,
        message="Document uploaded and indexed successfully.",
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    container: AppContainer = Depends(get_container),
) -> DocumentListResponse:
    """List all uploaded documents and their processing status."""
    docs = container.document_service.list_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@router.get("/{document_id}", response_model=DocumentMetadata)
def get_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> DocumentMetadata:
    """Retrieve metadata for a specific document."""
    return container.document_service.get_document(document_id)


@router.delete("/{document_id}")
def delete_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    """Delete a document, its stored file, and its indexed vectors."""
    container.document_service.get_document(document_id)
    removed_chunks = container.vector_store.delete_document_chunks(document_id)
    container.document_service.delete_document(document_id)
    return {
        "message": f"Document '{document_id}' deleted ({removed_chunks} chunk(s) removed from index)."
    }

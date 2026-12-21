"""Pydantic schemas for documents, chunks, search, and Q&A."""

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    """Processing lifecycle status for an uploaded document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class DocumentMetadata(BaseModel):
    """Stored metadata for an uploaded document."""

    document_id: str
    filename: str
    file_extension: str
    file_size_bytes: int
    storage_path: str
    status: DocumentStatus = DocumentStatus.UPLOADED
    chunk_count: int = 0
    error_message: str | None = None
    uploaded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DocumentUploadResponse(BaseModel):
    """API response returned after uploading a document."""

    document_id: str
    filename: str
    file_size_bytes: int
    status: DocumentStatus
    chunk_count: int = 0
    message: str


class DocumentListResponse(BaseModel):
    """API response listing stored documents."""

    documents: list[DocumentMetadata]
    total: int


class ExtractedPage(BaseModel):
    """Extracted text content and source metadata for a page or document."""

    document_id: str
    filename: str
    page_number: int | None = None
    text: str


class DocumentChunk(BaseModel):
    """A cleaned text chunk with full source provenance metadata."""

    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    text: str


class RetrievedChunk(BaseModel):
    """A retrieved chunk with its similarity score."""

    chunk: DocumentChunk
    score: float


class SourceReference(BaseModel):
    """Source citation grounded in an actual retrieved document chunk."""

    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    score: float
    excerpt: str


class SearchRequest(BaseModel):
    """Request body for semantic search."""

    query: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)


class SearchResponse(BaseModel):
    """Response body for semantic search."""

    query: str
    results: list[SourceReference]
    total: int


class ChatAskRequest(BaseModel):
    """Request body for RAG question answering."""

    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = None
    session_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=100)


class ChatAskResponse(BaseModel):
    """Response body for RAG question answering."""

    session_id: str
    question: str
    answer: str
    sources: list[SourceReference]
    has_sufficient_context: bool


class SessionTurn(BaseModel):
    """Single Q&A turn stored in a conversation session."""

    question: str
    answer: str
    sources: list[SourceReference]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SessionHistoryResponse(BaseModel):
    """Full Q&A history for a session."""

    session_id: str
    turns: list[SessionTurn]

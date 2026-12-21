"""Unit tests for Phase 3: document upload, validation, and safe storage."""

from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import (
    DocumentNotFoundError,
    EmptyFileError,
    FileTooLargeError,
    InvalidFilePathError,
    UnsupportedFileError,
)
from app.models.schemas import DocumentStatus
from app.services.document_service import DocumentService
from app.utils.file_handler import sanitize_filename


@pytest.fixture
def doc_service(tmp_path: Path) -> DocumentService:
    """Create an isolated DocumentService using temporary directories."""
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        vector_store_dir=tmp_path / "data" / "faiss_index",
        max_file_size_mb=1,
    )
    return DocumentService(settings=settings, registry_path=tmp_path / "data" / "documents.json")


def test_store_valid_txt_upload(doc_service: DocumentService, tmp_path: Path) -> None:
    """Valid upload generates unique ID, preserves filename, and writes to upload_dir."""
    meta = doc_service.store_upload("report.txt", b"Quarterly revenue summary.")

    assert meta.filename == "report.txt"
    assert meta.file_extension == ".txt"
    assert meta.file_size_bytes == len(b"Quarterly revenue summary.")
    assert meta.status == DocumentStatus.UPLOADED
    stored_file = Path(meta.storage_path)
    assert stored_file.exists()
    assert stored_file.parent == (tmp_path / "uploads").resolve()
    assert stored_file.name == f"{meta.document_id}.txt"


def test_duplicate_filenames_do_not_collide(doc_service: DocumentService) -> None:
    """Uploading the same filename twice creates two distinct files and IDs."""
    first = doc_service.store_upload("notes.txt", b"First version")
    second = doc_service.store_upload("notes.txt", b"Second version")

    assert first.document_id != second.document_id
    assert first.storage_path != second.storage_path
    assert Path(first.storage_path).read_bytes() == b"First version"
    assert Path(second.storage_path).read_bytes() == b"Second version"


def test_unsupported_extension_raises_error(doc_service: DocumentService) -> None:
    """Unsupported file extensions are rejected."""
    with pytest.raises(UnsupportedFileError, match="Unsupported file type"):
        doc_service.store_upload("script.exe", b"binary")


def test_empty_file_raises_error(doc_service: DocumentService) -> None:
    """Empty files are rejected."""
    with pytest.raises(EmptyFileError):
        doc_service.store_upload("empty.pdf", b"")


def test_oversized_file_raises_error(doc_service: DocumentService) -> None:
    """Files exceeding max_file_size_mb are rejected."""
    oversized = b"a" * (1024 * 1024 + 1)
    with pytest.raises(FileTooLargeError, match="exceeds maximum allowed size"):
        doc_service.store_upload("huge.txt", oversized)


def test_path_traversal_is_sanitized(doc_service: DocumentService, tmp_path: Path) -> None:
    """Directory traversal sequences in filename cannot escape upload_dir."""
    meta = doc_service.store_upload("../../etc/passwd.txt", b"safe content")
    assert meta.filename == "passwd.txt"
    assert Path(meta.storage_path).parent == (tmp_path / "uploads").resolve()


def test_empty_filename_rejected() -> None:
    """Empty or dot-only filenames raise InvalidFilePathError."""
    with pytest.raises(InvalidFilePathError):
        sanitize_filename("   ")
    with pytest.raises(InvalidFilePathError):
        sanitize_filename("..")


def test_get_list_update_and_delete_document(doc_service: DocumentService) -> None:
    """Verify full CRUD lifecycle and missing-document error handling."""
    meta = doc_service.store_upload("guide.docx", b"fake docx bytes")
    fetched = doc_service.get_document(meta.document_id)
    assert fetched.document_id == meta.document_id

    updated = doc_service.update_status(meta.document_id, DocumentStatus.PROCESSED, chunk_count=4)
    assert updated.status == DocumentStatus.PROCESSED
    assert updated.chunk_count == 4

    docs = doc_service.list_documents()
    assert len(docs) == 1

    doc_service.delete_document(meta.document_id)
    assert not Path(meta.storage_path).exists()
    assert doc_service.list_documents() == []

    with pytest.raises(DocumentNotFoundError):
        doc_service.get_document(meta.document_id)

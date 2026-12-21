"""Service for validating, storing, listing, and deleting uploaded documents."""

import json
import logging
import os
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.core.config import Settings
from app.core.exceptions import DocumentNotFoundError
from app.models.schemas import DocumentMetadata, DocumentStatus
from app.utils.file_handler import (
    delete_stored_file,
    sanitize_filename,
    save_uploaded_file,
    validate_file_content,
    validate_file_extension,
)

logger = logging.getLogger(__name__)


class DocumentService:
    """Manages uploaded document files and their persisted metadata registry."""

    def __init__(self, settings: Settings, registry_path: Path | None = None) -> None:
        self._settings = settings
        self._upload_dir = settings.upload_dir
        self._registry_path = registry_path or (
            settings.vector_store_dir.parent / "documents.json"
        )
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._upload_dir.mkdir(parents=True, exist_ok=True)

    def _load_registry(self) -> dict[str, dict]:
        """Load document metadata dictionary from disk."""
        if not self._registry_path.exists():
            return {}
        raw = self._registry_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        return json.loads(raw)

    def _save_registry(self, registry: dict[str, dict]) -> None:
        """Atomically persist document metadata dictionary to disk."""
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self._registry_path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(registry, tmp, indent=2, default=str)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, self._registry_path)

    def store_upload(self, raw_filename: str | None, content: bytes) -> DocumentMetadata:
        """Validate an uploaded file, store it safely, and record its metadata."""
        filename = sanitize_filename(raw_filename)
        extension = validate_file_extension(filename, self._settings.allowed_extension_set)
        validate_file_content(content, self._settings.max_file_size_bytes)

        document_id = str(uuid.uuid4())
        stored_path = save_uploaded_file(
            upload_dir=self._upload_dir,
            document_id=document_id,
            extension=extension,
            content=content,
        )

        metadata = DocumentMetadata(
            document_id=document_id,
            filename=filename,
            file_extension=extension,
            file_size_bytes=len(content),
            storage_path=str(stored_path),
            status=DocumentStatus.UPLOADED,
        )

        registry = self._load_registry()
        registry[document_id] = metadata.model_dump(mode="json")
        self._save_registry(registry)

        logger.info("Registered document %s (%s)", document_id, filename)
        return metadata

    def get_document(self, document_id: str) -> DocumentMetadata:
        """Retrieve metadata for a single document or raise DocumentNotFoundError."""
        registry = self._load_registry()
        record = registry.get(document_id)
        if not record:
            raise DocumentNotFoundError(document_id)
        return DocumentMetadata.model_validate(record)

    def list_documents(self) -> list[DocumentMetadata]:
        """Return all registered documents sorted newest first."""
        registry = self._load_registry()
        docs = [DocumentMetadata.model_validate(item) for item in registry.values()]
        docs.sort(key=lambda d: d.uploaded_at, reverse=True)
        return docs

    def update_status(
        self,
        document_id: str,
        status: DocumentStatus,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> DocumentMetadata:
        """Update processing status and chunk count for an existing document."""
        registry = self._load_registry()
        record = registry.get(document_id)
        if not record:
            raise DocumentNotFoundError(document_id)

        metadata = DocumentMetadata.model_validate(record)
        metadata.status = status
        if chunk_count is not None:
            metadata.chunk_count = chunk_count
        metadata.error_message = error_message

        registry[document_id] = metadata.model_dump(mode="json")
        self._save_registry(registry)
        return metadata

    def delete_document(self, document_id: str) -> None:
        """Delete a document's stored file and remove it from the metadata registry."""
        registry = self._load_registry()
        record = registry.get(document_id)
        if not record:
            raise DocumentNotFoundError(document_id)

        metadata = DocumentMetadata.model_validate(record)
        delete_stored_file(metadata.storage_path, self._upload_dir)

        del registry[document_id]
        self._save_registry(registry)
        logger.info("Deleted document %s (%s)", document_id, metadata.filename)

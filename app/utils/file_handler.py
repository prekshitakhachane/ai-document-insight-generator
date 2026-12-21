"""Safe file validation, sanitization, and local storage utilities."""

import logging
import re
from pathlib import Path, PurePath

from app.core.exceptions import (
    EmptyFileError,
    FileTooLargeError,
    InvalidFilePathError,
    UnsupportedFileError,
)

logger = logging.getLogger(__name__)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


def sanitize_filename(raw_filename: str | None) -> str:
    """Extract and sanitize a safe display filename, stripping any directory paths."""
    if not raw_filename or not raw_filename.strip():
        raise InvalidFilePathError("Filename cannot be empty.")

    # Normalize Windows/POSIX separators before taking the final path component
    normalized = raw_filename.replace("\\", "/")
    base_name = PurePath(normalized).name.strip()

    if not base_name or base_name in {".", ".."}:
        raise InvalidFilePathError("Invalid filename.")

    cleaned = _SAFE_FILENAME_RE.sub("_", base_name).strip(" .")
    if not cleaned:
        raise InvalidFilePathError("Filename contains no valid characters.")

    return cleaned


def validate_file_extension(filename: str, allowed_extensions: set[str]) -> str:
    """Validate and return the lowercase file extension."""
    ext = Path(filename).suffix.lower()
    if not ext or ext not in allowed_extensions:
        allowed_str = ", ".join(sorted(allowed_extensions))
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or 'none'}'. Allowed types: {allowed_str}."
        )
    return ext


def validate_file_content(content: bytes, max_size_bytes: int) -> None:
    """Validate that uploaded bytes are non-empty and within the size limit."""
    if not content:
        raise EmptyFileError("Uploaded file is empty.")

    if len(content) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise FileTooLargeError(
            f"File size ({len(content)} bytes) exceeds maximum allowed size ({max_mb:.1f} MB)."
        )


def save_uploaded_file(
    upload_dir: Path,
    document_id: str,
    extension: str,
    content: bytes,
) -> Path:
    """Persist validated file bytes under `<upload_dir>/<document_id><extension>`."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = upload_dir.resolve()
    target_path = (resolved_dir / f"{document_id}{extension}").resolve()

    # Defense-in-depth: ensure resolved target stays inside upload_dir
    if resolved_dir not in target_path.parents:
        raise InvalidFilePathError("Resolved storage path escapes upload directory.")

    target_path.write_bytes(content)
    logger.info("Saved uploaded file to %s (%d bytes)", target_path.name, len(content))
    return target_path


def delete_stored_file(storage_path: str | Path, upload_dir: Path) -> None:
    """Safely delete a stored file if it exists inside `upload_dir`."""
    resolved_dir = upload_dir.resolve()
    target_path = Path(storage_path).resolve()

    if resolved_dir not in target_path.parents:
        raise InvalidFilePathError("Cannot delete file outside upload directory.")

    if target_path.exists() and target_path.is_file():
        target_path.unlink()
        logger.info("Deleted stored file %s", target_path.name)

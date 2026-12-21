"""Custom domain exceptions for safe, structured error handling."""


class AppError(Exception):
    """Base application exception with a safe user-facing message."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class UnsupportedFileError(AppError):
    """Raised when an uploaded file has an unsupported extension."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class EmptyFileError(AppError):
    """Raised when an uploaded or extracted file contains no content."""

    def __init__(self, message: str = "Uploaded file is empty.") -> None:
        super().__init__(message, status_code=400)


class FileTooLargeError(AppError):
    """Raised when an uploaded file exceeds the configured size limit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=413)


class InvalidFilePathError(AppError):
    """Raised when a file path fails security or traversal validation."""

    def __init__(self, message: str = "Invalid file path.") -> None:
        super().__init__(message, status_code=400)


class DocumentNotFoundError(AppError):
    """Raised when a requested document ID does not exist."""

    def __init__(self, document_id: str) -> None:
        super().__init__(f"Document '{document_id}' not found.", status_code=404)


class ExtractionError(AppError):
    """Raised when text extraction fails (e.g., corrupted or encrypted file)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=422)


class EmbeddingError(AppError):
    """Raised when embedding generation fails."""

    def __init__(self, message: str = "Failed to generate text embeddings.") -> None:
        super().__init__(message, status_code=502)


class VectorStoreError(AppError):
    """Raised when vector store persistence or search fails."""

    def __init__(self, message: str = "Vector store operation failed.") -> None:
        super().__init__(message, status_code=500)


class LLMError(AppError):
    """Raised when the external LLM provider fails or times out."""

    def __init__(self, message: str = "LLM provider request failed.", status_code: int = 502) -> None:
        super().__init__(message, status_code=status_code)


class SessionNotFoundError(AppError):
    """Raised when a requested session ID does not exist."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"Session '{session_id}' not found.", status_code=404)

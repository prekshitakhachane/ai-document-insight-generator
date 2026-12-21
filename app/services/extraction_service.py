"""Format-specific text extraction services for PDF, TXT, and DOCX files."""

import logging
from pathlib import Path
from typing import Protocol

import pymupdf
from docx import Document as DocxDocument

from app.core.exceptions import EmptyFileError, ExtractionError, UnsupportedFileError
from app.models.schemas import DocumentMetadata, ExtractedPage

logger = logging.getLogger(__name__)


class TextExtractor(Protocol):
    """Protocol for format-specific document extractors."""

    def extract(self, file_path: Path, document_id: str, filename: str) -> list[ExtractedPage]:
        """Extract text pages with source metadata from a file."""
        ...


class PdfExtractor:
    """Extracts text page-by-page from PDF documents using PyMuPDF."""

    def extract(self, file_path: Path, document_id: str, filename: str) -> list[ExtractedPage]:
        try:
            doc = pymupdf.open(file_path)
        except Exception as exc:
            logger.warning("Failed to open PDF %s: %s", filename, exc)
            raise ExtractionError(f"Failed to open PDF '{filename}': file may be corrupted.") from exc

        try:
            if doc.needs_pass or doc.is_encrypted:
                raise ExtractionError(
                    f"PDF '{filename}' is password-protected and cannot be processed."
                )

            pages: list[ExtractedPage] = []
            for page_idx in range(len(doc)):
                page = doc.load_page(page_idx)
                text = page.get_text("text")
                if text and text.strip():
                    pages.append(
                        ExtractedPage(
                            document_id=document_id,
                            filename=filename,
                            page_number=page_idx + 1,
                            text=text,
                        )
                    )
        except ExtractionError:
            raise
        except Exception as exc:
            logger.warning("Error reading PDF %s: %s", filename, exc)
            raise ExtractionError(f"Failed to extract text from PDF '{filename}'.") from exc
        finally:
            doc.close()

        if not pages:
            raise EmptyFileError(
                f"No extractable text found in PDF '{filename}'. "
                "Scanned or image-only PDFs without OCR are not supported."
            )

        return pages


class TxtExtractor:
    """Extracts text from plain-text (.txt) files."""

    def extract(self, file_path: Path, document_id: str, filename: str) -> list[ExtractedPage]:
        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            raise ExtractionError(f"Failed to read text file '{filename}'.") from exc

        if b"\x00" in raw_bytes:
            raise ExtractionError(f"File '{filename}' appears to be binary, not valid plain text.")

        text: str | None = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if text is None:
            raise ExtractionError(f"Could not decode text file '{filename}' with supported encodings.")

        if not text.strip():
            raise EmptyFileError(f"Text file '{filename}' contains no readable text.")

        return [
            ExtractedPage(
                document_id=document_id,
                filename=filename,
                page_number=None,
                text=text,
            )
        ]


class DocxExtractor:
    """Extracts paragraphs and table text from Word (.docx) documents."""

    def extract(self, file_path: Path, document_id: str, filename: str) -> list[ExtractedPage]:
        try:
            doc = DocxDocument(str(file_path))
        except Exception as exc:
            logger.warning("Failed to open DOCX %s: %s", filename, exc)
            raise ExtractionError(
                f"Failed to open DOCX '{filename}': file may be corrupted or invalid."
            ) from exc

        parts: list[str] = []
        for paragraph in doc.paragraphs:
            if paragraph.text and paragraph.text.strip():
                parts.append(paragraph.text.strip())

        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if row_cells:
                    parts.append(" | ".join(row_cells))

        combined = "\n".join(parts)
        if not combined.strip():
            raise EmptyFileError(f"DOCX file '{filename}' contains no readable text.")

        return [
            ExtractedPage(
                document_id=document_id,
                filename=filename,
                page_number=None,
                text=combined,
            )
        ]


class ExtractionService:
    """Dispatches document extraction to the appropriate format-specific extractor."""

    def __init__(self) -> None:
        self._extractors: dict[str, TextExtractor] = {
            ".pdf": PdfExtractor(),
            ".txt": TxtExtractor(),
            ".docx": DocxExtractor(),
        }

    def extract(self, metadata: DocumentMetadata) -> list[ExtractedPage]:
        """Extract text pages from a stored document using its metadata."""
        ext = metadata.file_extension.lower()
        extractor = self._extractors.get(ext)
        if extractor is None:
            raise UnsupportedFileError(f"No extractor registered for extension '{ext}'.")

        file_path = Path(metadata.storage_path)
        if not file_path.exists():
            raise ExtractionError(f"Stored file for '{metadata.filename}' could not be found.")

        pages = extractor.extract(
            file_path=file_path,
            document_id=metadata.document_id,
            filename=metadata.filename,
        )
        logger.info(
            "Extracted %d page/section(s) from %s (%s)",
            len(pages),
            metadata.filename,
            metadata.document_id,
        )
        return pages

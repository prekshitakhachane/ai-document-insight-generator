"""Text cleaning and configurable overlapping chunking service."""

import logging
import re

from app.core.exceptions import EmptyFileError
from app.models.schemas import DocumentChunk, ExtractedPage

logger = logging.getLogger(__name__)

# Control chars excluding \n (0x0A) and \t (0x09)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(raw_text: str) -> str:
    """Normalize line breaks and whitespace while preserving paragraphs and meaning."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)

    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        normalized_line = _HORIZONTAL_WS_RE.sub(" ", line).strip()
        cleaned_lines.append(normalized_line)

    joined = "\n".join(cleaned_lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()


class ChunkingService:
    """Splits cleaned document pages into overlapping chunks with metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """Split a single cleaned text string into overlapping chunks."""
        if not text or not text.strip():
            return []

        if len(text) <= self._chunk_size:
            return [text.strip()]

        chunks: list[str] = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + self._chunk_size, text_len)

            if end < text_len:
                end = self._find_split_boundary(text, start, end)

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break

            next_start = end - self._chunk_overlap
            start = next_start if next_start > start else end

        return chunks

    def _find_split_boundary(self, text: str, start: int, max_end: int) -> int:
        """Prefer splitting at paragraph, sentence, or word boundaries inside the window."""
        min_split = start + int((max_end - start) * 0.5)
        window = text[min_split:max_end]

        for separator in ("\n\n", "\n", ". ", "? ", "! ", " "):
            idx = window.rfind(separator)
            if idx != -1:
                return min_split + idx + len(separator)

        return max_end

    def chunk_pages(self, pages: list[ExtractedPage]) -> list[DocumentChunk]:
        """Clean and chunk extracted pages, preserving document and page metadata."""
        all_chunks: list[DocumentChunk] = []
        chunk_index = 0

        for page in pages:
            cleaned = clean_text(page.text)
            if not cleaned:
                continue

            for piece in self.split_text(cleaned):
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{page.document_id}_chunk_{chunk_index}",
                        document_id=page.document_id,
                        filename=page.filename,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=piece,
                    )
                )
                chunk_index += 1

        if not all_chunks:
            raise EmptyFileError("Document produced no usable text chunks after cleaning.")

        logger.info(
            "Generated %d chunk(s) for document %s",
            len(all_chunks),
            pages[0].document_id if pages else "unknown",
        )
        return all_chunks

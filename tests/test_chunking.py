"""Unit tests for Phase 5: text cleaning and configurable chunking."""

import pytest

from app.core.exceptions import EmptyFileError
from app.models.schemas import ExtractedPage
from app.services.chunking_service import ChunkingService, clean_text


def test_clean_text_normalizes_whitespace_and_preserves_paragraphs() -> None:
    """Line breaks, tabs, and extra spaces are normalized without losing paragraphs."""
    raw = "  Hello   world!\r\n\r\n\r\nSecond\t\tparagraph with $100.50.  \x00"
    cleaned = clean_text(raw)
    assert cleaned == "Hello world!\n\nSecond paragraph with $100.50."


def test_chunking_service_invalid_params_raise() -> None:
    """Invalid chunk_size or chunk_overlap >= chunk_size is rejected."""
    with pytest.raises(ValueError):
        ChunkingService(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        ChunkingService(chunk_size=200, chunk_overlap=200)


def test_chunk_pages_preserves_metadata_and_overlap() -> None:
    """Multi-page extraction yields sequential chunk_index, page numbers, and overlap."""
    pages = [
        ExtractedPage(
            document_id="doc-1",
            filename="manual.pdf",
            page_number=1,
            text="Sentence one is here. Sentence two follows closely. Sentence three ends page one.",
        ),
        ExtractedPage(
            document_id="doc-1",
            filename="manual.pdf",
            page_number=2,
            text="Page two starts with new details.",
        ),
    ]

    chunker = ChunkingService(chunk_size=50, chunk_overlap=15)
    chunks = chunker.chunk_pages(pages)

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.document_id == "doc-1" and c.filename == "manual.pdf" for c in chunks)
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert all(len(c.text) <= 50 for c in chunks)


def test_chunk_pages_empty_after_cleaning_raises() -> None:
    """Pages with only whitespace/control characters raise EmptyFileError."""
    pages = [
        ExtractedPage(document_id="doc-2", filename="blank.txt", page_number=None, text="  \r\n\t ")
    ]
    chunker = ChunkingService(chunk_size=500, chunk_overlap=50)
    with pytest.raises(EmptyFileError):
        chunker.chunk_pages(pages)

"""Unit tests for Phase 4: PDF, TXT, and DOCX text extraction."""

from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument

from app.core.exceptions import EmptyFileError, ExtractionError
from app.models.schemas import DocumentMetadata
from app.services.extraction_service import ExtractionService


def _make_metadata(path: Path, ext: str, doc_id: str = "doc-1") -> DocumentMetadata:
    return DocumentMetadata(
        document_id=doc_id,
        filename=f"sample{ext}",
        file_extension=ext,
        file_size_bytes=path.stat().st_size,
        storage_path=str(path),
    )


def test_extract_pdf_with_pages(tmp_path: Path) -> None:
    """PDF extraction preserves 1-indexed page numbers and text per page."""
    pdf_path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Page one executive summary.")
    page2 = pdf.new_page()
    page2.insert_text((72, 72), "Page two financial details.")
    pdf.save(pdf_path)
    pdf.close()

    service = ExtractionService()
    pages = service.extract(_make_metadata(pdf_path, ".pdf"))

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "executive summary" in pages[0].text
    assert pages[1].page_number == 2
    assert "financial details" in pages[1].text


def test_extract_password_protected_pdf_raises_error(tmp_path: Path) -> None:
    """Encrypted/password-protected PDFs raise a clear ExtractionError."""
    pdf_path = tmp_path / "locked.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Confidential content")
    pdf.save(pdf_path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="secret")
    pdf.close()

    service = ExtractionService()
    with pytest.raises(ExtractionError, match="password-protected"):
        service.extract(_make_metadata(pdf_path, ".pdf"))


def test_extract_corrupted_pdf_raises_error(tmp_path: Path) -> None:
    """Corrupted PDF bytes raise ExtractionError."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf-body")

    service = ExtractionService()
    with pytest.raises(ExtractionError, match="corrupted"):
        service.extract(_make_metadata(bad_pdf, ".pdf"))


def test_extract_txt_success_and_empty_error(tmp_path: Path) -> None:
    """TXT extraction handles UTF-8 text and rejects whitespace-only files."""
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Line 1\nLine 2 with unicode: café", encoding="utf-8")

    service = ExtractionService()
    pages = service.extract(_make_metadata(txt_path, ".txt"))
    assert len(pages) == 1
    assert pages[0].page_number is None
    assert "café" in pages[0].text

    empty_txt = tmp_path / "blank.txt"
    empty_txt.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(EmptyFileError):
        service.extract(_make_metadata(empty_txt, ".txt"))


def test_extract_docx_paragraphs_and_tables(tmp_path: Path) -> None:
    """DOCX extraction captures both paragraphs and table cell content."""
    docx_path = tmp_path / "report.docx"
    doc = DocxDocument()
    doc.add_paragraph("Project Overview")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    doc.save(docx_path)

    service = ExtractionService()
    pages = service.extract(_make_metadata(docx_path, ".docx"))

    assert len(pages) == 1
    assert pages[0].page_number is None
    assert "Project Overview" in pages[0].text
    assert "Metric | Value" in pages[0].text


def test_extract_corrupted_docx_raises_error(tmp_path: Path) -> None:
    """Corrupted DOCX files raise ExtractionError."""
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a zip archive")

    service = ExtractionService()
    with pytest.raises(ExtractionError, match="corrupted"):
        service.extract(_make_metadata(bad_docx, ".docx"))

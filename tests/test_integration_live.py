r"""Optional live integration test with a real configured LLM and SentenceTransformer model.

Run manually only when `.env` has a valid OPENAI_API_KEY or GEMINI_API_KEY:
    $env:RUN_LIVE_INTEGRATION="1"; .\.venv\Scripts\pytest.exe -m integration -v
"""

import os
from pathlib import Path

import pytest

from app.core.config import get_settings
from app.core.dependencies import AppContainer


@pytest.mark.integration
def test_live_rag_end_to_end(tmp_path: Path) -> None:
    """Verify real local SentenceTransformer + FAISS + configured LLM provider."""
    if os.getenv("RUN_LIVE_INTEGRATION") != "1":
        pytest.skip("Set RUN_LIVE_INTEGRATION=1 to run live provider integration test.")

    settings = get_settings().model_copy(
        update={
            "upload_dir": tmp_path / "uploads",
            "vector_store_dir": tmp_path / "data" / "faiss_index",
        }
    )
    container = AppContainer(settings=settings)

    meta = container.document_service.store_upload(
        "policy.txt",
        b"Employees receive 20 days of paid annual leave per calendar year.",
    )
    pages = container.extraction_service.extract(meta)
    chunks = container.chunking_service.chunk_pages(pages)
    embeddings = container.embedding_service.embed_texts([c.text for c in chunks])
    container.vector_store.add_chunks(chunks, embeddings)

    response = container.rag_service.ask(
        "How many days of paid annual leave do employees receive?",
        document_ids=[meta.document_id],
    )
    assert response.has_sufficient_context is True
    assert "20" in response.answer
    assert len(response.sources) == 1

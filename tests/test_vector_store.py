"""Unit tests for Phase 7: FAISS vector store persistence, filtering, and deletion."""

from pathlib import Path

import pytest

from app.core.exceptions import VectorStoreError
from app.models.schemas import DocumentChunk
from app.vector_store.vector_store_service import VectorStoreService


def _chunk(doc_id: str, idx: int, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc_id}_chunk_{idx}",
        document_id=doc_id,
        filename=f"{doc_id}.txt",
        page_number=1,
        chunk_index=idx,
        text=text,
    )


def test_add_search_and_reload_persistence(tmp_path: Path) -> None:
    """Chunks and embeddings persist to disk and reload cleanly."""
    store_dir = tmp_path / "faiss"
    store = VectorStoreService(store_dir)

    chunks = [
        _chunk("doc-a", 0, "Python FastAPI web framework"),
        _chunk("doc-b", 0, "Financial quarterly earnings"),
    ]
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    store.add_chunks(chunks, embeddings)
    assert store.total_chunks == 2

    # Reload from disk in a fresh instance
    reloaded = VectorStoreService(store_dir)
    assert reloaded.total_chunks == 2

    results = reloaded.search([1.0, 0.0, 0.0], top_k=1)
    assert len(results) == 1
    assert results[0].chunk.document_id == "doc-a"
    assert results[0].score == pytest.approx(1.0)


def test_document_filtering_prevents_cross_document_leakage(tmp_path: Path) -> None:
    """Filtering by document_ids strictly isolates results to selected documents."""
    store = VectorStoreService(tmp_path / "faiss")
    store.add_chunks(
        [
            _chunk("doc-a", 0, "Alpha secret"),
            _chunk("doc-b", 0, "Beta info"),
        ],
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
        ],
    )

    results = store.search([1.0, 0.0, 0.0], top_k=5, document_ids=["doc-b"])
    assert len(results) == 1
    assert results[0].chunk.document_id == "doc-b"

    assert store.search([1.0, 0.0, 0.0], top_k=5, document_ids=[]) == []


def test_delete_document_chunks_rebuilds_index(tmp_path: Path) -> None:
    """Deleting a document removes only its chunks and keeps remaining vectors searchable."""
    store_dir = tmp_path / "faiss"
    store = VectorStoreService(store_dir)
    store.add_chunks(
        [
            _chunk("doc-a", 0, "Alpha 1"),
            _chunk("doc-b", 0, "Beta 1"),
            _chunk("doc-a", 1, "Alpha 2"),
        ],
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
        ],
    )

    removed = store.delete_document_chunks("doc-a")
    assert removed == 2
    assert store.total_chunks == 1

    reloaded = VectorStoreService(store_dir)
    assert reloaded.total_chunks == 1
    results = reloaded.search([0.0, 1.0, 0.0], top_k=5)
    assert len(results) == 1
    assert results[0].chunk.document_id == "doc-b"


def test_dimension_mismatch_raises_vector_store_error(tmp_path: Path) -> None:
    """Mismatched embedding dimensions are rejected cleanly."""
    store = VectorStoreService(tmp_path / "faiss")
    store.add_chunks([_chunk("doc-a", 0, "Test")], [[1.0, 0.0, 0.0]])

    with pytest.raises(VectorStoreError, match="dimension mismatch"):
        store.add_chunks([_chunk("doc-b", 0, "Bad dim")], [[1.0, 0.0]])


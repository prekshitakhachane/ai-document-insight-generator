"""FAISS vector store service with metadata persistence, filtering, and deletion."""

import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import faiss
import numpy as np

from app.core.exceptions import VectorStoreError
from app.models.schemas import DocumentChunk, RetrievedChunk

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Manages a persistent FAISS IndexFlatIP alongside chunk metadata."""

    def __init__(self, store_dir: Path) -> None:
        self._store_dir = store_dir
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._store_dir / "index.faiss"
        self._meta_path = self._store_dir / "metadata.json"

        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[DocumentChunk] = []
        self._dimension: int | None = None

        self._load()

    def _load(self) -> None:
        """Load existing FAISS index and chunk metadata from disk if present."""
        if not self._index_path.exists() and not self._meta_path.exists():
            return

        if not (self._index_path.exists() and self._meta_path.exists()):
            raise VectorStoreError(
                "Vector store is in an inconsistent state (missing index or metadata file)."
            )

        try:
            self._index = faiss.read_index(str(self._index_path))
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._dimension = raw.get("dimension")
            self._metadata = [DocumentChunk.model_validate(item) for item in raw.get("chunks", [])]
            if self._index.ntotal != len(self._metadata):
                raise VectorStoreError("FAISS index count does not match metadata count.")
            logger.info("Loaded FAISS index with %d chunk(s)", len(self._metadata))
        except VectorStoreError:
            raise
        except Exception as exc:
            logger.exception("Failed to load FAISS vector store from %s", self._store_dir)
            raise VectorStoreError("Failed to load vector database from disk.") from exc

    def _save(self) -> None:
        """Persist FAISS index and chunk metadata atomically."""
        self._store_dir.mkdir(parents=True, exist_ok=True)
        try:
            if self._index is not None:
                faiss.write_index(self._index, str(self._index_path))
            elif self._index_path.exists():
                self._index_path.unlink()

            payload = {
                "dimension": self._dimension,
                "chunks": [chunk.model_dump(mode="json") for chunk in self._metadata],
            }
            with NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._store_dir,
                delete=False,
                suffix=".tmp",
            ) as tmp:
                json.dump(payload, tmp, indent=2)
                tmp_path = Path(tmp.name)
            os.replace(tmp_path, self._meta_path)
        except Exception as exc:
            logger.exception("Failed to persist FAISS vector store")
            raise VectorStoreError("Failed to persist vector database.") from exc

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed chunks."""
        return len(self._metadata)

    def add_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        """Add document chunks and their normalized embeddings to the FAISS index."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Number of chunks must match number of embeddings.")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise VectorStoreError("Embeddings must be a 2D array matching chunk count.")

        dim = int(vectors.shape[1])
        if self._index is None:
            self._dimension = dim
            self._index = faiss.IndexFlatIP(dim)
        elif self._dimension != dim:
            raise VectorStoreError(
                f"Embedding dimension mismatch: expected {self._dimension}, got {dim}."
            )

        self._index.add(vectors)
        self._metadata.extend(chunks)
        self._save()
        logger.info("Indexed %d chunk(s); total=%d", len(chunks), len(self._metadata))

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Search for the top_k most similar chunks, optionally filtered by document_ids."""
        if self._index is None or self._index.ntotal == 0 or top_k <= 0:
            return []

        if document_ids is not None and len(document_ids) == 0:
            return []

        query_vec = np.asarray([query_embedding], dtype=np.float32)
        if query_vec.ndim != 2 or query_vec.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding dimension mismatch: expected {self._dimension}, got {query_vec.shape[1]}."
            )

        search_params = None
        available = self._index.ntotal

        if document_ids is not None:
            allowed = set(document_ids)
            matching_indices = [
                idx for idx, chunk in enumerate(self._metadata) if chunk.document_id in allowed
            ]
            if not matching_indices:
                return []
            selector = faiss.IDSelectorArray(np.asarray(matching_indices, dtype=np.int64))
            search_params = faiss.SearchParameters(sel=selector)
            available = len(matching_indices)

        k = min(top_k, available)
        scores, indices = self._index.search(query_vec, k, params=search_params)

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._metadata[idx],
                    score=float(score),
                )
            )
        return results

    def delete_document_chunks(self, document_id: str) -> int:
        """Remove all chunks belonging to `document_id` and rebuild the FAISS index."""
        if not self._metadata or self._index is None:
            return 0

        keep_indices = [
            idx for idx, chunk in enumerate(self._metadata) if chunk.document_id != document_id
        ]
        removed_count = len(self._metadata) - len(keep_indices)
        if removed_count == 0:
            return 0

        if not keep_indices:
            self._index = None
            self._metadata = []
            self._dimension = None
            self._save()
            logger.info("Deleted all %d chunk(s) for document %s; index cleared", removed_count, document_id)
            return removed_count

        surviving_vectors = np.vstack(
            [self._index.reconstruct(idx) for idx in keep_indices]
        ).astype(np.float32)

        new_index = faiss.IndexFlatIP(self._dimension)
        new_index.add(surviving_vectors)

        self._index = new_index
        self._metadata = [self._metadata[idx] for idx in keep_indices]
        self._save()
        logger.info(
            "Deleted %d chunk(s) for document %s; remaining=%d",
            removed_count,
            document_id,
            len(self._metadata),
        )
        return removed_count

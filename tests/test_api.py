"""End-to-end FastAPI API tests using mocked embeddings and LLM."""

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.dependencies import AppContainer, get_container
from app.main import app
from app.services.embedding_service import EmbeddingService


class DeterministicEmbeddingProvider:
    """Fast deterministic embedding provider for API tests."""

    @property
    def dimension(self) -> int:
        return 3

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        lower = query.lower()
        if "budget" in lower or "finance" in lower:
            return [1.0, 0.0, 0.0]
        if "roadmap" in lower or "launch" in lower:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class DeterministicLLMProvider:
    """Returns grounded mock answers without network calls."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return "Based on the uploaded document, the Q3 budget is $50,000."


@pytest.fixture
def client(tmp_path: Path):
    """Create a TestClient with an isolated AppContainer."""
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        vector_store_dir=tmp_path / "data" / "faiss_index",
        max_file_size_mb=1,
    )
    container = AppContainer(
        settings=settings,
        embedding_service=EmbeddingService(provider=DeterministicEmbeddingProvider()),
        llm_provider=DeterministicLLMProvider(),
    )
    app.dependency_overrides[get_container] = lambda: container
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_full_document_search_qa_session_and_delete_flow(client: TestClient) -> None:
    """Exercise upload -> list -> get -> search -> ask -> session -> delete end-to-end."""
    # 1. Upload TXT
    txt_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("budget.txt", b"The Q3 finance budget is $50,000.", "text/plain")},
    )
    assert txt_resp.status_code == 201
    doc_id = txt_resp.json()["document_id"]
    assert txt_resp.json()["status"] == "processed"
    assert txt_resp.json()["chunk_count"] == 1

    # 2. List & Get
    list_resp = client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    get_resp = client.get(f"/api/v1/documents/{doc_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["filename"] == "budget.txt"

    # 3. Semantic Search
    search_resp = client.post(
        "/api/v1/search",
        json={"query": "What is the budget?", "document_ids": [doc_id], "top_k": 3},
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["total"] == 1
    assert "50,000" in search_resp.json()["results"][0]["excerpt"]

    # 4. RAG Q&A + Session
    ask_resp = client.post(
        "/api/v1/chat/ask",
        json={"question": "What is the Q3 budget?", "document_ids": [doc_id]},
    )
    assert ask_resp.status_code == 200
    body = ask_resp.json()
    assert body["has_sufficient_context"] is True
    assert "$50,000" in body["answer"]
    assert len(body["sources"]) == 1
    session_id = body["session_id"]

    # 5. Session History & Delete
    sess_resp = client.get(f"/api/v1/sessions/{session_id}")
    assert sess_resp.status_code == 200
    assert len(sess_resp.json()["turns"]) == 1

    del_sess = client.delete(f"/api/v1/sessions/{session_id}")
    assert del_sess.status_code == 200
    assert client.get(f"/api/v1/sessions/{session_id}").status_code == 404

    # 6. Delete Document & verify cleanup
    del_doc = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_doc.status_code == 200
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404


def test_upload_pdf_and_error_cases(client: TestClient, tmp_path: Path) -> None:
    """Verify PDF upload succeeds and invalid/empty/corrupt files return structured errors."""
    pdf_path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Product launch roadmap for Q4.")
    pdf.save(pdf_path)
    pdf.close()

    ok = client.post(
        "/api/v1/documents/upload",
        files={"file": ("roadmap.pdf", pdf_path.read_bytes(), "application/pdf")},
    )
    assert ok.status_code == 201
    assert ok.json()["chunk_count"] >= 1

    bad_ext = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty.status_code == 400

    corrupt_pdf = client.post(
        "/api/v1/documents/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4 broken", "application/pdf")},
    )
    assert corrupt_pdf.status_code == 422

# AI Document Insight Generator (RAG-Based Application)

## 1. Project Overview
A Retrieval-Augmented Generation (RAG) REST API built with Python 3.12, FastAPI, local Sentence Transformers, FAISS, and configurable OpenAI or Google Gemini LLMs. Users can upload PDF, TXT, or DOCX documents, run semantic vector search, and ask natural-language questions answered strictly from retrieved document passages with verifiable source citations.

## 2. Business Problem
Manual keyword search across lengthy reports, technical manuals, and business documents misses semantic intent. This application retrieves passages by semantic similarity and uses an LLM to synthesize concise, source-grounded answers.

## 3. RAG Architecture
```
Upload (PDF/TXT/DOCX) -> Extraction (PyMuPDF/TXT/python-docx) -> Cleaning & Chunking
  -> Local Embeddings (Sentence Transformers) -> FAISS IndexFlatIP + Metadata Store

User Question -> Query Embedding -> FAISS Semantic Search (Top-K, document_id filter)
  -> Prompt Builder (<document_context> isolation) -> OpenAI / Gemini -> Answer + Sources
```

## 4. Technology Stack
- **Language:** Python 3.12+
- **API Framework:** FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`
- **Document Processing:** PyMuPDF (`pymupdf`), `python-docx`
- **Embeddings:** Local `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Vector Store:** FAISS (`faiss-cpu`, `IndexFlatIP`) + atomic JSON metadata store
- **LLM Providers:** Configurable `openai` (`gpt-4o-mini`) or `gemini` (`gemini-2.5-flash`)
- **Testing:** `pytest`, `httpx` / FastAPI `TestClient`

## 5. Folder Structure
```text
app/
├── main.py                         # FastAPI app & global error handlers
├── api/
│   ├── document_routes.py          # Upload, list, get, delete endpoints
│   └── chat_routes.py              # Search, Q&A, session history endpoints
├── core/
│   ├── config.py                   # Validated environment settings
│   ├── dependencies.py             # Service container & DI wiring
│   └── exceptions.py               # Domain exceptions
├── models/
│   └── schemas.py                  # Pydantic request/response/domain models
├── prompts/
│   └── qa_prompt.py                # Grounded system prompt & untrusted data isolation
├── services/
│   ├── document_service.py         # Upload registry & lifecycle management
│   ├── extraction_service.py       # PDF, TXT, DOCX extractors
│   ├── chunking_service.py         # Text cleaning & overlapping chunker
│   ├── embedding_service.py        # Local Sentence Transformers wrapper
│   ├── retrieval_service.py        # Query embedding & filtered FAISS search
│   ├── session_service.py          # Q&A session history persistence
│   └── rag_service.py              # RAG orchestration & OpenAI/Gemini providers
├── utils/
│   └── file_handler.py             # Sanitization, validation, safe disk storage
└── vector_store/
    └── vector_store_service.py     # Persistent FAISS index & rebuild-on-delete
docs/
└── testing_guide.md                # Step-by-step manual & automated testing guide
tests/                              # Automated unit, API, and optional live tests
```

## 6. Installation Instructions (Windows PowerShell)
```powershell
# 1. Create virtual environment (Python 3.11+)
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Environment Configuration
```powershell
Copy-Item .env.example .env
```
Edit `.env` to set `LLM_PROVIDER` (`openai` or `gemini`) and the corresponding API key (`OPENAI_API_KEY` or `GEMINI_API_KEY`). Never commit `.env` to Git.

## 8. Running the Application
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload
```
Open Swagger UI at `http://127.0.0.1:8000/docs`.

## 9. Supported Document Formats
- **PDF (`.pdf`)** — page-by-page extraction with 1-indexed page numbers; password-protected and image-only/scanned PDFs are rejected clearly (no OCR).
- **Plain Text (`.txt`)** — UTF-8/CP1252/Latin-1 decoding; binary files rejected.
- **Word (`.docx`)** — paragraphs and table rows extracted.

## 10. Document Processing, Chunking, Embeddings & Vector Search
- **Cleaning & Chunking:** Normalizes line breaks/whitespace while preserving paragraphs. Configurable `CHUNK_SIZE` (default `800`) and `CHUNK_OVERLAP` (default `150`). Larger chunks preserve broader context; smaller chunks improve pinpoint retrieval precision; overlap prevents sentences from being split across chunk boundaries.
- **Embeddings:** Local `all-MiniLM-L6-v2` produces L2-normalized vectors in batches (`EMBEDDING_BATCH_SIZE=32`). No document data leaves your machine during embedding.
- **Vector Store:** FAISS `IndexFlatIP` computes cosine similarity on normalized vectors. Filtering by `document_ids` uses `faiss.IDSelectorArray` to prevent cross-document leakage. Deleting a document rebuilds the index cleanly.

## 11. Prompt Engineering & Security
- Retrieved passages are wrapped in `<document_context>...</document_context>` and treated strictly as **untrusted passive data** to mitigate prompt injection.
- If no passages are retrieved, the system returns an honest fallback message without calling the LLM.
- Filenames are sanitized, stored under `<document_id><extension>`, and validated against path traversal and size limits (`MAX_FILE_SIZE_MB`).
- **Privacy Notice:** Only when calling `/api/v1/chat/ask` with retrieved context are the retrieved excerpts and your question sent to the configured external LLM provider (OpenAI or Google Gemini). Do not upload confidential documents when using external APIs.

## 12. REST API Endpoints
- `GET /health` — Service health check
- `POST /api/v1/documents/upload` — Upload & index a document
- `GET /api/v1/documents` — List uploaded documents
- `GET /api/v1/documents/{document_id}` — Get document metadata
- `DELETE /api/v1/documents/{document_id}` — Delete document file & vectors
- `POST /api/v1/search` — Semantic search (`query`, optional `document_ids`, `top_k`)
- `POST /api/v1/chat/ask` — RAG Q&A (`question`, optional `document_ids`, `session_id`, `top_k`)
- `GET /api/v1/sessions/{session_id}` — Get session Q&A history
- `DELETE /api/v1/sessions/{session_id}` — Clear session history

## 13. Testing Instructions
Run the automated test suite (mocked LLM & embeddings, no API key required):
```powershell
.\.venv\Scripts\pytest.exe -v
```
Run the optional live integration test (requires real API key in `.env`):
```powershell
$env:RUN_LIVE_INTEGRATION="1"; .\.venv\Scripts\pytest.exe -m integration -v
```
See [docs/testing_guide.md](docs/testing_guide.md) for the complete step-by-step manual testing walkthrough.

## 14. Limitations & Future Enhancements
- Scanned/image-only PDFs are not supported (no OCR).
- Single-node local JSON/FAISS persistence (for multi-user production scale, migrate metadata to PostgreSQL and vectors to a managed vector DB or partitioned index).
- Future enhancements: OCR support, streaming SSE responses, user authentication, and UI frontend.

---
*Independent Learning Project Disclaimer: Developed as a human-led portfolio project to demonstrate practical Python, FastAPI, FAISS, and RAG engineering.*

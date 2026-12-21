# Step-by-Step Testing Guide (Beginner-Friendly)

This guide walks you through testing **every feature** of the AI Document Insight Generator on your Windows PC.

---

## Part 1: Run Automated Tests (No API Key Needed)

1. Open PowerShell in `e:\Python Project 1`.
2. Run:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
3. **Expected result:** `36 passed, 1 skipped` (`test_integration_live.py` is skipped unless `RUN_LIVE_INTEGRATION=1` is set).

---

## Part 2: Start the Live Server on Your PC

1. **(Optional, only needed for `/api/v1/chat/ask`):** Copy `.env.example` to `.env` and add your `OPENAI_API_KEY` or `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   *(All upload, extraction, chunking, and `/api/v1/search` features work **without** any API key.)*
2. Start FastAPI:
   ```powershell
   .\.venv\Scripts\uvicorn.exe app.main:app --reload
   ```
3. Open your browser to: **http://127.0.0.1:8000/docs** (Swagger UI).

---

## Part 3: Test Every Feature in Swagger UI (`http://127.0.0.1:8000/docs`)

### Step 1: Health Check (`GET /health`)
- Click **GET /health** → **Try it out** → **Execute**.
- **Expected:** `200 OK` with `{"status": "ok", "app": "AI Document Insight Generator"}`.

### Step 2: Upload a Valid Document (`POST /api/v1/documents/upload`)
1. Create a small sample file `sample_policy.txt` on your PC with:
   ```text
   Company Leave Policy: Full-time employees receive 20 days of paid annual leave.
   Remote work is permitted up to 3 days per week with manager approval.
   ```
2. In Swagger UI, click **POST /api/v1/documents/upload** → **Try it out** → choose `sample_policy.txt` → **Execute**.
3. **Expected:** `201 Created` with `status: "processed"`, `chunk_count: 1`, and a `document_id`. **Copy the `document_id`**.
*(Note: The first upload downloads `all-MiniLM-L6-v2` (~90 MB) once into local cache.)*

### Step 3: List & Inspect Documents (`GET /api/v1/documents`, `GET /api/v1/documents/{document_id}`)
- Run **GET /api/v1/documents** → verify `total >= 1` and your file is listed.
- Run **GET /api/v1/documents/{document_id}** with your copied `document_id` → verify metadata matches.

### Step 4: Semantic Search (`POST /api/v1/search`)
- Click **POST /api/v1/search** → **Try it out** → enter:
  ```json
  {
    "query": "How many vacation days do employees get?",
    "document_ids": ["PASTE_YOUR_DOCUMENT_ID"],
    "top_k": 3
  }
  ```
- **Expected:** `200 OK` returning the matching chunk excerpt (`20 days of paid annual leave`), `filename`, `chunk_index`, and similarity `score`—even though the query said *"vacation"* instead of *"annual leave"*.

### Step 5: Ask Questions with RAG (`POST /api/v1/chat/ask`) *(Requires API Key in `.env`)*
- Click **POST /api/v1/chat/ask** → **Try it out** → enter:
  ```json
  {
    "question": "How many days can I work remotely?",
    "document_ids": ["PASTE_YOUR_DOCUMENT_ID"]
  }
  ```
- **Expected:** `200 OK` with `has_sufficient_context: true`, an answer stating **3 days per week**, a `session_id`, and `sources` matching the uploaded document.
- **Follow-up test:** Send another question with the returned `session_id` to verify conversation continuity.
- **Missing-context test:** Ask `"What is the CEO's favorite color?"` → the LLM should honestly state there is not enough information in the document.

### Step 6: Session History (`GET` & `DELETE /api/v1/sessions/{session_id}`)
- Run **GET /api/v1/sessions/{session_id}** → verify your Q&A turns are recorded.
- Run **DELETE /api/v1/sessions/{session_id}** → verify `200 OK`, then `GET` again returns `404 Not Found`.

### Step 7: Negative / Error-Handling Tests
- **Unsupported file:** Upload a `.jpg` or `.exe` → **Expected:** `400 Bad Request`.
- **Empty file:** Upload a 0-byte `.txt` → **Expected:** `400 Bad Request`.
- **Corrupted PDF:** Rename a plain text file to `broken.pdf` and upload → **Expected:** `422 Unprocessable Entity`.
- **Missing document:** `GET /api/v1/documents/does-not-exist` → **Expected:** `404 Not Found`.

### Step 8: Delete Document & Verify Cleanup (`DELETE /api/v1/documents/{document_id}`)
- Run **DELETE /api/v1/documents/{document_id}** → **Expected:** `200 OK` confirming chunks were removed from FAISS.
- Run **POST /api/v1/search** without `document_ids` → verify the deleted document's text no longer appears.

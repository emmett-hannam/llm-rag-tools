# Local RAG (Step 5) — Local LLM Answer Generation

This project runs **fully locally**:
- Documents are ingested from `data/docs/` into a local **Chroma** vector store
- Queries retrieve top matches (RAG)
- A **local LLM** generates an answer grounded in the retrieved context

No web search, no hosted APIs.

---

## 1) Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Install & run Ollama (local LLM runtime)

Install Ollama (platform-specific). Then:

ollama serve

In another terminal, pull a small model:

ollama pull llama3.2:3b

Defaults used by the backend:

    LLM_PROVIDER=ollama

    OLLAMA_URL=http://127.0.0.1:11434

    OLLAMA_MODEL=llama3.2:3b

You can override with env vars.

Example:

export OLLAMA_MODEL=llama3.2:3b

## 3) Run backend

```bash
uvicorn backend.main:app --reload --port 8000
```

Check:

    GET http://127.0.0.1:8000/health

## 4) Run frontend

Serve frontend/ with any static server, for example:

```bash
cd frontend
python -m http.server 5173
```

Open:

    http://127.0.0.1:5173

## 5) How it works
Ingest

Click Ingest sample docs (or call):

```bash
curl -X POST http://127.0.0.1:8000/api/ingest
```

Ask (RAG + local LLM)

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is this project about?"}'
```

Example response shape:

{
  "answer": "…LLM-generated answer grounded in retrieved context…",
  "sources": [
    {"source":"data/docs/about-emmett.md","score":0.512,"snippet":"…"}
  ],
  "meta": {
    "request_id": "…",
    "timestamp": "…",
    "llm": {"provider":"ollama","ollama_url":"http://127.0.0.1:11434","ollama_model":"llama3.2:3b"}
  }
}

## 6) Graceful failure

If Ollama is not running, /api/ask returns 503 with a helpful JSON error.
The frontend will show the error message in the status line.
Env vars

Backend:

    DOCS_DIR (default data/docs)

    CHROMA_DIR (default data/chroma)

    CHROMA_COLLECTION (default kb_docs)

    EMBED_MODEL (default sentence-transformers/all-MiniLM-L6-v2)

    TOP_K (default 5)

    MAX_CONTEXT_CHARS (default 6000)

LLM:

    LLM_PROVIDER (default ollama)

    OLLAMA_URL (default http://127.0.0.1:11434)

    OLLAMA_MODEL (default llama3.2:3b)


---

# Step 5 — Local LLM Answer Generation (Completed ✅)
Status: ✅ Local manual verification passed

What was implemented

- Added a local LLM client wrapper (`backend/llm.py`) using **Ollama over HTTP**
- Added a **context packer** (`build_context`) that formats top-k retrieved snippets with source + score and applies a char cap
- Updated `/api/ask` to: **retrieve → build context → generate LLM answer → return AskResponse** with sources unchanged
- Added minimal frontend **“Generating…”** loading/disabled state and preserved ingest + rendering

Files created/modified

- backend/llm.py — created — local LLM client wrapper
- backend/main.py — updated — /api/ask now calls LLM with retrieved context
- backend/schemas.py — updated — backward-compatible optional meta.llm
- frontend/app.js — updated — loading state + render LLM answer
- README.md — updated — local LLM setup + env vars
- requirements.txt — updated — added requests

Key functions / endpoints (headers only)

- def generate_answer(query: str, context: str) -> str
- def build_context(matches: list[Match], max_chars: int = ...) -> str
- @app.post("/api/ask") — now returns LLM-generated answer

How to run

- LLM runtime: `ollama serve` and `ollama pull llama3.2:3b`
- Backend: `uvicorn backend.main:app --reload --port 8000`
- Frontend: `cd frontend && python -m http.server 5173`
- Open: `http://127.0.0.1:5173`

Verification

- Ingest → Ask produces an LLM answer that references retrieved content
- /api/ask returns 200 with populated answer + sources
- UI shows “Generating…” then displays answer
- Graceful failure if LLM runtime is off

Notes / Next Step

- Step 6 can add web search as an optional tool + citations, still preserving RAG.


## Running the System (Local-Only)

This project uses **three local processes** that must be running simultaneously:
1) Ollama (local LLM runtime)
2) Backend (FastAPI + RAG, Python 3.11)
3) Frontend (static UI)

Each should be run in its **own terminal**.

---

### Terminal 1 — Ollama (Local LLM)

Ollama runs the local language model used for answer generation.

#### Install (one-time)
Download and install from:
https://ollama.com/download

On macOS, open **Ollama.app** once to start the background service.

#### Verify Ollama is running
```bash
curl http://127.0.0.1:11434/api/tags
```
Pull the model (one-time)
```bash
ollama pull llama3.2:3b
```
(Optional: use a smaller/faster model)
```bash
ollama pull llama3.2:1b
```
Ollama typically runs automatically in the background after installation.
If needed, you can also start it manually:
```bash
ollama serve
```
Terminal 2 — Backend (FastAPI + RAG)

The backend must use Python 3.11 due to library compatibility.
Create and activate the Python 3.11 virtual environment
```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
```
Confirm:

```bash
python --version
```
# Python 3.11.x

Install dependencies
```bash
pip install -r requirements.txt
```
Run the backend
```bash
uvicorn backend.main:app --reload --port 8000
```
Verify backend
```bash
curl http://127.0.0.1:8000/health
```
Terminal 3 — Frontend (Static UI)

The frontend is a static site and does not require Python packages or a virtual environment.

```bash
cd frontend
python -m http.server 5173
```
Open in browser:

http://127.0.0.1:5173
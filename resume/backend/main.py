from __future__ import annotations

import glob
import os
import uuid
from pathlib import Path
from typing import List, Tuple

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from .schemas import AskRequest, AskResponse, Meta, SourceMatch, now_iso
from .llm import build_context, generate_answer, llm_identity

# ----------------------------
# Config
# ----------------------------
ROOT = Path(__file__).resolve().parents[1]  # repo root (backend/..)
DOCS_DIR = Path(os.getenv("DOCS_DIR", str(ROOT / "data" / "docs")))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(ROOT / "data" / "chroma")))
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "kb_docs")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(os.getenv("TOP_K", "5"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))

# ----------------------------
# App
# ----------------------------
app = FastAPI(title="Local RAG (Step 5)", version="0.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_embedder = None
_client = None
_collection = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def get_collection():
    global _client, _collection
    if _collection is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(COLLECTION_NAME)
    return _collection


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    i = 0
    while i < len(text):
        j = min(len(text), i + chunk_size)
        chunks.append(text[i:j])
        i = max(j - overlap, j)
    return chunks


def ingest_docs() -> dict:
    """
    Ingest .md/.txt files under data/docs into Chroma.
    Uses naive chunking + sentence-transformers embeddings.
    """
    col = get_collection()
    embedder = get_embedder()

    files = []
    if DOCS_DIR.exists():
        files.extend(glob.glob(str(DOCS_DIR / "**" / "*.md"), recursive=True))
        files.extend(glob.glob(str(DOCS_DIR / "**" / "*.txt"), recursive=True))

    if not files:
        return {"indexed_chunks": 0, "docs_dir": str(DOCS_DIR), "message": "No .md/.txt files found."}

    ids = []
    docs = []
    metas = []

    for fp in files:
        p = Path(fp)
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for idx, chunk in enumerate(chunk_text(content), start=1):
            chunk_id = f"{p.name}::chunk{idx}"
            ids.append(chunk_id)
            docs.append(chunk)
            metas.append({"source": str(p.relative_to(ROOT))})

    if not ids:
        return {"indexed_chunks": 0, "docs_dir": str(DOCS_DIR), "message": "No readable content to index."}

    embeddings = embedder.encode(docs, normalize_embeddings=True).tolist()

    # Upsert: delete existing ids then add (simple + robust for local dev)
    try:
        col.delete(ids=ids)
    except Exception:
        pass
    col.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metas)

    return {"indexed_chunks": len(ids), "docs_dir": str(DOCS_DIR)}


def retrieve(query: str, top_k: int = TOP_K) -> List[SourceMatch]:
    col = get_collection()
    embedder = get_embedder()

    q_emb = embedder.encode([query], normalize_embeddings=True).tolist()[0]
    res = col.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]  # Chroma distance: lower is more similar

    matches: List[SourceMatch] = []
    for doc, meta, dist in zip(docs, metas, dists):
        source = (meta or {}).get("source", "unknown")
        # Convert distance to a "score" where higher is better
        score = 1.0 / (1.0 + float(dist))
        snippet = (doc or "").strip()
        if len(snippet) > 200:
            snippet = snippet[:200].rstrip() + "…"
        matches.append(SourceMatch(source=source, score=score, snippet=snippet))

    # Sort by score desc
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/ingest")
def api_ingest():
    return ingest_docs()


@app.post("/api/ask", response_model=AskResponse)
def api_ask(req: AskRequest):
    request_id = str(uuid.uuid4())
    matches = retrieve(req.query, top_k=TOP_K)
    context = build_context(matches, max_chars=MAX_CONTEXT_CHARS)

    try:
        answer = generate_answer(req.query, context)
    except RuntimeError as e:
        # Graceful failure: helpful 503 message
        raise HTTPException(
            status_code=503,
            detail={
                "message": str(e),
                "hint": "If using Ollama: run `ollama serve` and pull the model, "
                        "e.g. `ollama pull llama3.2:3b`.",
                "llm": llm_identity(),
            },
        )

    meta = Meta(
        request_id=request_id,
        timestamp=now_iso(),
        llm=llm_identity(),
    )

    return AskResponse(answer=answer, sources=matches, meta=meta)

from fastapi.responses import StreamingResponse
import json

@app.post("/api/ask/stream")
def api_ask_stream(req: AskRequest):
    request_id = str(uuid.uuid4())
    matches = retrieve(req.query, top_k=TOP_K)
    context = build_context(matches, max_chars=MAX_CONTEXT_CHARS)

    # We'll stream NDJSON lines: one JSON object per line
    def gen():
        # Send sources/meta first
        yield json.dumps({
            "type": "meta",
            "request_id": request_id,
            "timestamp": now_iso(),
            "sources": [m.model_dump() for m in matches],
        }) + "\n"

        # Stream tokens from Ollama
        # NOTE: This uses Ollama's stream=True mode directly.
        import requests
        from .llm import _env  # if you kept _env internal, just re-implement it here.

        ollama_url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

        prompt = f"""You are a helpful assistant. Answer using ONLY the context.
USER QUESTION:
{req.query}

{context}

ANSWER:
"""

        try:
            with requests.post(
                f"{ollama_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": True,
                      "options": {"num_predict": 220, "temperature": 0.2}},
                stream=True,
                timeout=120,
            ) as r:
                if r.status_code != 200:
                    yield json.dumps({"type": "error", "message": r.text[:500]}) + "\n"
                    return

                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    obj = json.loads(line)
                    token = obj.get("response", "")
                    if token:
                        yield json.dumps({"type": "token", "text": token}) + "\n"
                    if obj.get("done"):
                        yield json.dumps({"type": "done"}) + "\n"
                        return
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")

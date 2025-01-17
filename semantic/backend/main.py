# PATH: backend/main.py
from __future__ import annotations

import os
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.entities_api import router as entities_router
from backend.entity_expansion import build_entity_preface
from backend.entity_store import EntityCardStore
from backend.embedder import get_embedder
from backend.llm import generate_grounded_answer, pack_context_from_citations
from backend.retrieval import Retriever, RetrievalConfig
from backend.schemas import AskRequest, AskResponse, Meta
from backend.schemas import LLMInfo  # make sure this import exists


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


app = FastAPI(title="Local Knowledge Base")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Step 6 entities router
app.include_router(entities_router)

# Test seam: tests set backend.main.retriever = StubRetriever()
retriever: Optional[Any] = None


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """
    Backward-compatible factory expected by tests (they call get_retriever.cache_clear()).
    Reads both old + new env var names.
    """
    chroma_dir = os.getenv("CHROMA_DIR", "data/chroma")

    # old tests use CHROMA_COLLECTION; newer docs used CHUNKS_COLLECTION
    collection = os.getenv("CHROMA_COLLECTION") or os.getenv("CHUNKS_COLLECTION") or "chunks"

    # old tests use EMBEDDING_MODEL; newer docs used EMBEDDER_MODEL
    embedder_model = os.getenv("EMBEDDING_MODEL") or os.getenv("EMBEDDER_MODEL") or "all-MiniLM-L6-v2"

    # old tests use RETRIEVAL_TOP_K; config may accept top_k (optional)
    top_k_env = os.getenv("RETRIEVAL_TOP_K")
    top_k = int(top_k_env) if top_k_env and top_k_env.isdigit() else 5

    cfg_kwargs = {"chroma_dir": chroma_dir, "collection": collection, "top_k": top_k}
    for k in ("embedder_model", "embedding_model", "model_name"):
        try:
            cfg = RetrievalConfig(**{**cfg_kwargs, k: embedder_model})
            break
        except TypeError:
            cfg = None  # try next
    if cfg is None:
        cfg = RetrievalConfig(**cfg_kwargs)

    return Retriever(cfg)


def _get_retriever_any() -> Any:
    """
    Prefer injected global retriever (test seam).
    Otherwise use cached get_retriever().
    """
    global retriever
    if retriever is not None:
        return retriever
    return get_retriever()


def _get_entity_store() -> EntityCardStore:
    chroma_dir = os.getenv("CHROMA_DIR", "data/chroma")
    collection = os.getenv("ENTITY_CARDS_COLLECTION", "entity_cards")
    return EntityCardStore(chroma_dir=chroma_dir, collection=collection)


def _call_retriever(r: Any, query: str) -> Any:
    for method_name in ("search", "retrieve", "query", "run", "ask"):
        fn = getattr(r, method_name, None)
        if callable(fn):
            return fn(query)

    if callable(r):
        return r(query)

    raise AttributeError("Retriever object has no supported method (search/retrieve/query/run/ask/__call__).")

def _extract_sources_and_citations(result: Any) -> tuple[list[Any], list[dict]]:
    sources: Any = None
    citations: Any = None

    # 1) Dict-style normalized results
    if isinstance(result, dict):
        sources = result.get("sources")
        citations = result.get("citations")

        # 2) Raw Chroma query -> normalize into sources
        if sources is None:
            docs = result.get("documents")
            metas = result.get("metadatas")
            dists = result.get("distances")
            ids_ = result.get("ids")

            if isinstance(docs, list) and docs and isinstance(docs[0], list):
                docs0 = docs[0]
                metas0 = metas[0] if isinstance(metas, list) and metas and isinstance(metas[0], list) else [None] * len(docs0)
                dists0 = dists[0] if isinstance(dists, list) and dists and isinstance(dists[0], list) else [None] * len(docs0)
                ids0 = ids_[0] if isinstance(ids_, list) and ids_ and isinstance(ids_[0], list) else [None] * len(docs0)

                built_sources = []
                for text, md, dist, cid in zip(docs0, metas0, dists0, ids0):
                    md = md or {}
                    built_sources.append(
                        {
                            "source": md.get("source", ""),
                            "doc_type": md.get("doc_type", ""),
                            "score": dist,
                            "excerpt": (text or "")[:400],
                            "excerpts": [(text or "")[:400]] if text else [],
                            "chunk_ids": [cid] if cid else [],
                        }
                    )
                sources = built_sources

    # Object-style results
    if sources is None:
        sources = getattr(result, "sources", None)
    if citations is None:
        citations = getattr(result, "citations", None)

    if sources is None:
        sources = []
    if citations is None:
        citations = []

    # Build citations from sources if needed (your existing code is fine)
    if not citations and sources:
        built: list[dict] = []
        for i, s in enumerate(sources, start=1):
            src = s.get("source") if isinstance(s, dict) else getattr(s, "source", None)
            doc_type = s.get("doc_type") if isinstance(s, dict) else getattr(s, "doc_type", None)
            excerpt = s.get("excerpt") if isinstance(s, dict) else getattr(s, "excerpt", None)

            if excerpt is None:
                excerpts = s.get("excerpts") if isinstance(s, dict) else getattr(s, "excerpts", None)
                if isinstance(excerpts, list) and excerpts:
                    excerpt = excerpts[0]

            chunk_ids = s.get("chunk_ids") if isinstance(s, dict) else getattr(s, "chunk_ids", None)
            score = s.get("score") if isinstance(s, dict) else getattr(s, "score", None)

            built.append(
                {
                    "id": i,
                    "source": src or "",
                    "doc_type": doc_type or "",
                    "chunks_used": len(chunk_ids) if isinstance(chunk_ids, list) else 0,
                    "best_distance": score,
                    "excerpt": excerpt or "",
                    "chunk_ids": chunk_ids if isinstance(chunk_ids, list) else [],
                }
            )
        citations = built

    return list(sources), list(citations)


# Test seam: tests monkeypatch mainmod.llm_generate
def llm_generate(query: str, packed_context: str, citations: List[Dict[str, Any]]) -> str:
    # citations are not required by Ollama call, but tests expect this signature
    return generate_grounded_answer(query=query, packed_context=packed_context)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "timestamp": _utc_now_iso()}


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    r = _get_retriever_any()

    # Optional Step 6 entity expansion (SAFE + bounded)
    entity_preface = ""
    if os.getenv("ENTITY_EXPANSION_ENABLED", "0") == "1":
        try:
            store = _get_entity_store()
            embedder = get_embedder(os.getenv("EMBEDDING_MODEL") or os.getenv("EMBEDDER_MODEL") or "all-MiniLM-L6-v2")
            q_emb = embedder.embed([req.query])[0]
            hits = store.search(query_embedding=q_emb, top_k=5)
            entity_preface = build_entity_preface(hits, max_chars=450)
        except Exception:
            entity_preface = ""

    # Retrieval
    result = _call_retriever(r, req.query)
    sources, citations = _extract_sources_and_citations(result)

    request_id = ""
    if isinstance(result, dict):
        request_id = (result.get("meta") or {}).get("request_id", "") or ""
    else:
        meta_obj = getattr(result, "meta", {}) or {}
        request_id = meta_obj.get("request_id", "") if isinstance(meta_obj, dict) else ""

    meta = Meta(request_id=request_id, timestamp=_utc_now_iso())

    # If Ollama enabled: use LLM; otherwise deterministic placeholder
    if os.getenv("OLLAMA_ENABLED", "0") == "1":
        packed = pack_context_from_citations(citations, char_budget=5000)
        if entity_preface:
            packed = f"{entity_preface}\n\n{packed}".strip()

        meta.llm = LLMInfo(
            enabled=True,
            model=os.getenv("OLLAMA_MODEL", "llama3"),
            host=os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_URL") or "http://localhost:11434",
        )

        answer = llm_generate(req.query, packed, citations)
        return AskResponse(answer=answer, sources=sources, citations=citations, meta=meta)

    placeholder = f"(placeholder) I searched the local knowledge base for: '{req.query}'."
    if entity_preface:
        placeholder += "\n\n" + entity_preface
    return AskResponse(answer=placeholder, sources=sources, citations=citations, meta=meta)




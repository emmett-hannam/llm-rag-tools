from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer


# ----------------------------
# Config
# ----------------------------

DEFAULT_COLLECTION = "docs"
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

# Chunking tuned for dev simplicity (character-based, model-agnostic)
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120


@dataclass
class Match:
    text: str
    source: str
    score: float  # higher is better


_model: Optional[SentenceTransformer] = None
_client: Optional[chromadb.PersistentClient] = None
_collection: Optional[Collection] = None


def _repo_root() -> Path:
    """
    backend/ is a top-level folder in the repo.
    This returns the repo root (parent of backend/).
    """
    return Path(__file__).resolve().parents[1]


def _ensure_dirs() -> Path:
    root = _repo_root()
    data_dir = root / "data"
    chroma_dir = data_dir / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chroma_dir


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(DEFAULT_EMBED_MODEL)
    return _model


def _get_collection() -> Collection:
    global _client, _collection
    if _collection is not None:
        return _collection

    chroma_dir = _ensure_dirs()
    _client = chromadb.PersistentClient(path=str(chroma_dir))

    # get_or_create_collection keeps dev smooth; we can version later if needed
    _collection = _client.get_or_create_collection(
        name=DEFAULT_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    return _collection


def _iter_text_files(path: Path) -> Iterable[Path]:
    for p in path.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            yield p


def _read_text(p: Path) -> str:
    # UTF-8 with replacement keeps ingestion resilient
    return p.read_text(encoding="utf-8", errors="replace")


def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if chunk_size <= 0:
        return [text]
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 4)

    chunks: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + chunk_size)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j == n:
            break
        i = max(j - overlap, 0)
    return chunks


def _stable_chunk_id(source_rel: str, chunk_index: int) -> str:
    # Stable IDs let us re-ingest without duplicating (we upsert via delete+add below)
    return f"{source_rel}::chunk{chunk_index}"


def ingest_documents(
    path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """
    Loads .md/.txt files under `path`, chunks, embeds, and stores in persistent Chroma.

    Returns:
        docs_indexed: number of chunks indexed (not number of files)
    """
    root = _repo_root()
    target = (root / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()

    if not target.exists() or not target.is_dir():
        raise ValueError(f"Ingest path not found or not a directory: {target}")

    collection = _get_collection()
    model = _get_model()

    # Build batch
    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for file_path in _iter_text_files(target):
        rel = str(file_path.relative_to(root))
        text = _read_text(file_path)
        chunks = _chunk_text(text, chunk_size=chunk_size, overlap=overlap)

        for idx, chunk in enumerate(chunks):
            ids.append(_stable_chunk_id(rel, idx))
            documents.append(chunk)
            metadatas.append(
                {
                    "source": rel,
                    "chunk_index": idx,
                }
            )

    if not documents:
        return 0

    # To avoid duplicates across repeated ingests, delete existing IDs then add.
    # Chroma supports delete(where=...) but stable IDs are simplest here.
    try:
        collection.delete(ids=ids)
    except Exception:
        # safe fallback: if delete fails (e.g., empty store), proceed
        pass

    embeddings = model.encode(documents, normalize_embeddings=True).tolist()

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return len(documents)


def query_similar(query: str, k: int = 5) -> List[Match]:
    """
    Returns top-k chunks for the query.

    Score:
      We store embeddings normalized and use cosine space; Chroma returns distance.
      Convert to a 'higher is better' score via: score = 1 - distance (clamped).
    """
    query = (query or "").strip()
    if not query:
        return []

    k = max(1, min(int(k), 20))

    collection = _get_collection()
    model = _get_model()

    q_emb = model.encode([query], normalize_embeddings=True).tolist()

    res = collection.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    matches: List[Match] = []
    for doc, meta, dist in zip(docs, metas, dists):
        source = (meta or {}).get("source", "unknown")
        try:
            d = float(dist)
        except Exception:
            d = 1.0

        score = max(0.0, min(1.0, 1.0 - d))
        matches.append(
            Match(
                text=str(doc),
                source=str(source),
                score=score,
            )
        )

    return matches

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from backend.embeddings import DEFAULT_MODEL_NAME, get_embedder

DEFAULT_COLLECTION = "chunks"


def _iso_date_to_epoch_seconds(s: str) -> float:
    """
    Convert ISO date/datetime string to epoch seconds (float).
    Accepts:
      - YYYY-MM-DD
      - ISO datetime like 2024-02-01T12:34:56Z / with offset
    """
    s = s.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _ensure_scalar_metadata(md: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chroma requires metadata values be scalar: str/int/float/bool.
    Also, the installed Chroma version requires numeric operands for $gte/$lte,
    so we materialize numeric timestamp fields used for filtering.
    """
    out: Dict[str, Any] = {}
    for k, v in md.items():
        if isinstance(v, bool) or isinstance(v, (str, int, float)):
            out[k] = v
            continue
        # Encode lists as a stable string for exact-match filtering
        if isinstance(v, list):
            out[k] = "|".join(str(x) for x in v)
            continue
        # Drop unsupported values (dicts, None, etc.)
    # Add numeric time fields if present as ISO strings
    ts = out.get("time_start")
    te = out.get("time_end")
    if isinstance(ts, str) and "time_start_ts" not in out:
        out["time_start_ts"] = _iso_date_to_epoch_seconds(ts)
    if isinstance(te, str) and "time_end_ts" not in out:
        out["time_end_ts"] = _iso_date_to_epoch_seconds(te)
    return out


def index_chroma(
    *,
    chunks_jsonl: Path,
    chroma_dir: Path,
    collection_name: str = DEFAULT_COLLECTION,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Index chunks.jsonl into a persistent ChromaDB.

    Returns a dict for backward compatibility with existing tests:
      {"indexed": <int>, "collection": <str>, "model": <str>, "chroma_dir": <str>}
    """
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    coll = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    embedder = get_embedder(model_name)

    rows = _read_jsonl(chunks_jsonl)

    ids_batch: List[str] = []
    docs_batch: List[str] = []
    metas_batch: List[Dict[str, Any]] = []
    total = 0

    def flush() -> None:
        nonlocal total
        if not ids_batch:
            return
        embeddings = embedder.embed_texts(docs_batch)
        coll.upsert(ids=ids_batch, documents=docs_batch, embeddings=embeddings, metadatas=metas_batch)
        total += len(ids_batch)
        ids_batch.clear()
        docs_batch.clear()
        metas_batch.clear()

    for row in rows:
        chunk_id = str(row["chunk_id"])
        doc_id = str(row["doc_id"])
        text = str(row["text"])
        md = row.get("metadata") or {}
        if not isinstance(md, dict):
            md = {}

        md2 = dict(md)
        md2.setdefault("chunk_id", chunk_id)
        md2.setdefault("doc_id", doc_id)
        md2 = _ensure_scalar_metadata(md2)

        ids_batch.append(chunk_id)
        docs_batch.append(text)
        metas_batch.append(md2)

        if len(ids_batch) >= batch_size:
            flush()

    flush()

    return {
        "indexed": total,
        "collection": collection_name,
        "model": model_name,
        "chroma_dir": str(chroma_dir),
    }

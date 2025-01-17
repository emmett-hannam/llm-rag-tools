from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.api.models.Collection import Collection  # type: ignore

from backend.embeddings import Embedder, get_embedder


@dataclass(frozen=True)
class RetrievalConfig:
    chroma_dir: str = "data/chroma"
    collection: str = "chunks"
    embedder_model: str = "all-MiniLM-L6-v2"
    top_k: int = 5


def _and_where(clauses: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not clauses:
        return {}
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _iso_date_to_epoch_seconds(s: str) -> float:
    """
    Convert ISO date/datetime string to epoch seconds (float).
    Accepts:
      - YYYY-MM-DD
      - ISO datetime like 2024-02-01T12:34:56Z / with offset
    """
    s = s.strip()
    # Date-only
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
        return dt.timestamp()

    # Datetime (allow trailing Z)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def build_where(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Build a Chroma `where` filter. All clauses are additive (AND).

    IMPORTANT (Chroma constraints in your installed version):
    - Allowed operators: $gt, $gte, $lt, $lte, $ne, $eq, $in, $nin
    - Range comparisons ($gte/$lte/etc.) require numbers, not strings.
    - There is NO "$contains" operator.

    Therefore:
    - doc_type uses $in
    - location uses $eq
    - people/projects/tags use exact matching via $in against a single scalar string
      (so these fields must be stored as a single canonical string value per chunk)
    - time_start/time_end are interpreted as an overlap window, but the stored metadata
      MUST be numeric epoch seconds: time_start_ts, time_end_ts

    This function uses where filters only (no Python post-filtering).
    """
    if not filters:
        return None

    clauses: List[Dict[str, Any]] = []

    doc_type = filters.get("doc_type")
    if isinstance(doc_type, list) and doc_type:
        clauses.append({"doc_type": {"$in": [str(x) for x in doc_type]}})

    location = filters.get("location")
    if isinstance(location, str) and location.strip():
        clauses.append({"location": {"$eq": location.strip()}})

    # Exact-match list filters (because $contains is not available)
    for key in ("people", "projects", "tags"):
        values = filters.get(key)
        if isinstance(values, list) and values:
            # AND across values: require each one via separate $in clause
            for v in values:
                if isinstance(v, str) and v.strip():
                    clauses.append({key: {"$in": [v.strip()]}})

    # Time overlap window using numeric epoch seconds stored in metadata:
    #   time_end_ts >= filter_start_ts AND time_start_ts <= filter_end_ts
    time_start = filters.get("time_start")
    time_end = filters.get("time_end")
    if isinstance(time_start, str) and time_start.strip():
        start_ts = _iso_date_to_epoch_seconds(time_start)
        clauses.append({"time_end_ts": {"$gte": float(start_ts)}})
    if isinstance(time_end, str) and time_end.strip():
        end_ts = _iso_date_to_epoch_seconds(time_end)
        clauses.append({"time_start_ts": {"$lte": float(end_ts)}})

    where = _and_where(clauses)
    return where or None


class Retriever:
    def __init__(self, cfg: RetrievalConfig):
        self.cfg = cfg
        self._embedder: Embedder = get_embedder(cfg.embedder_model)
        self._client = chromadb.PersistentClient(path=cfg.chroma_dir)
        self._collection: Collection = self._client.get_or_create_collection(
            name=cfg.collection,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def embedder_model(self) -> str:
        return self._embedder.model_name

    def query(
        self,
        query_text: str,
        *,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        k = int(top_k or self.cfg.top_k)
        qvec = self._embedder.embed([query_text])[0]
        where = build_where(filters)

        kwargs: Dict[str, Any] = {
            "query_embeddings": [qvec],
            "n_results": k,
            "include": ["metadatas", "documents", "distances"],
        }
        if where:
            kwargs["where"] = where

        return self._collection.query(**kwargs)
    
        # --- Compatibility API for backend.main + tests ---
    def search(self, query: str):
        # Prefer your "real" method names if they exist
        for name in ("retrieve", "query", "run", "ask", "get", "execute"):
            fn = getattr(self, name, None)
            if callable(fn):
                return fn(query)
        raise AttributeError(
            "Retriever has no callable method among retrieve/query/run/ask/get/execute."
        )

    def __call__(self, query: str):
        return self.search(query)

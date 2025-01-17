from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import chromadb
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.retrieval import RetrievalConfig, Retriever
from backend.citations import format_citations
from backend.schemas import SourceChunk


def _ts(date_yyyy_mm_dd: str) -> float:
    dt = datetime.fromisoformat(date_yyyy_mm_dd).replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


def _seed_collection(
    chroma_dir: str,
    collection: str,
    *,
    embedder_model: str = "__test__",
) -> None:
    """
    Create a tiny test collection with known metadata that supports filtering.

    This matches the constraints of the installed Chroma version:
      - metadata is scalar-only
      - no $contains operator
      - numeric comparisons only for $gte/$lte
    """
    client = chromadb.PersistentClient(path=chroma_dir)
    coll = client.get_or_create_collection(name=collection, metadata={"hnsw:space": "cosine"})

    r = Retriever(RetrievalConfig(chroma_dir=chroma_dir, collection=collection, embedder_model=embedder_model, top_k=10))
    embed = r._embedder.embed  # intentionally internal for test seeding

    docs = [
        "Fantasy football draft board and depth charts.",
        "Fantasy football scoring settings and league rules.",
        "Swim training notes at UVA pool; stroke rate work.",
    ]
    embs = embed(docs)

    ids = ["c1", "c2", "c3"]
    metadatas: List[Dict[str, Any]] = [
        {
            "chunk_id": "c1",
            "doc_id": "doc_ff",
            "source": "fantasy.md",
            "doc_type": "project",
            "people": "Emmett Hannam",
            "projects": "Fantasy Football Website",
            "tags": "rag",
            "location": "UVA",
            "time_start_ts": _ts("2024-01-01"),
            "time_end_ts": _ts("2024-12-31"),
        },
        {
            "chunk_id": "c2",
            "doc_id": "doc_ff",
            "source": "fantasy.md",
            "doc_type": "project",
            "people": "Emmett Hannam",
            "projects": "Fantasy Football Website",
            "tags": "sports",
            "location": "UVA",
            "time_start_ts": _ts("2024-06-01"),
            "time_end_ts": _ts("2024-06-30"),
        },
        {
            "chunk_id": "c3",
            "doc_id": "doc_swim",
            "source": "swim.md",
            "doc_type": "note",
            "people": "Emmett Hannam",
            "projects": "Swim Analytics",
            "tags": "training",
            "location": "AFC",
            "time_start_ts": _ts("2023-01-01"),
            "time_end_ts": _ts("2023-12-31"),
        },
    ]

    coll.upsert(ids=ids, documents=docs, embeddings=embs, metadatas=metadatas)


@pytest.fixture()
def seeded_retriever(tmp_path) -> Retriever:
    chroma_dir = str(tmp_path / "chroma")
    collection = "chunks"
    _seed_collection(chroma_dir, collection, embedder_model="__test__")
    return Retriever(RetrievalConfig(chroma_dir=chroma_dir, collection=collection, embedder_model="__test__", top_k=10))


def test_metadata_filters_constrain_results(seeded_retriever: Retriever) -> None:
    res = seeded_retriever.query(
        "training notes",
        top_k=10,
        filters={"doc_type": ["note"], "projects": ["Swim Analytics"]},
    )
    metas = res["metadatas"][0]
    assert len(metas) >= 1
    assert all(m["doc_id"] == "doc_swim" for m in metas)
    assert all(m["doc_type"] == "note" for m in metas)
    assert all(m.get("projects") == "Swim Analytics" for m in metas)


def test_time_range_filter_overlap(seeded_retriever: Retriever) -> None:
    res = seeded_retriever.query(
        "fantasy",
        top_k=10,
        filters={"time_start": "2024-02-01", "time_end": "2024-02-28"},
    )
    metas = res["metadatas"][0]
    assert len(metas) >= 1
    assert all(m["doc_id"] == "doc_ff" for m in metas)


def test_citation_grouping_multiple_chunks_to_one_doc() -> None:
    sources = [
        SourceChunk(
            chunk_id="c1",
            doc_id="doc_ff",
            source="fantasy.md",
            doc_type="project",
            score=0.22,
            text_preview="Fantasy football draft board…",
        ),
        SourceChunk(
            chunk_id="c2",
            doc_id="doc_ff",
            source="fantasy.md",
            doc_type="project",
            score=0.18,
            text_preview="Fantasy football scoring settings…",
        ),
        SourceChunk(
            chunk_id="c3",
            doc_id="doc_swim",
            source="swim.md",
            doc_type="note",
            score=0.30,
            text_preview="Swim training notes…",
        ),
    ]

    citations = format_citations(sources)
    assert len(citations) == 2

    ff = [c for c in citations if c.doc_id == "doc_ff"][0]
    assert ff.chunks_used == 2
    assert abs(ff.best_score - 0.18) < 1e-9
    assert "Fantasy football" in ff.excerpt


def test_api_ask_works_without_filters(tmp_path) -> None:
    """
    Modernized: avoid monkeypatching backend.main module-level config knobs.
    We inject the retriever directly via backend.main.retriever, which is the supported
    test seam and keeps the test focused on behavior.
    """
    from backend import main as mainmod

    chroma_dir = str(tmp_path / "chroma")
    collection = "chunks"
    _seed_collection(chroma_dir, collection, embedder_model="__test__")

    # Inject retriever directly (supported seam)
    mainmod.retriever = Retriever(
        RetrievalConfig(chroma_dir=chroma_dir, collection=collection, embedder_model="__test__", top_k=5)
    )

    client = TestClient(app)
    r = client.post("/api/ask", json={"query": "fantasy football"})
    assert r.status_code == 200
    body = r.json()

    assert "answer" in body
    assert "sources" in body
    assert isinstance(body["sources"], list)
    assert "citations" in body
    assert isinstance(body["citations"], list)

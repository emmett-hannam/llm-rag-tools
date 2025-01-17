from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.index_chroma import index_chroma, DEFAULT_COLLECTION


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_api_ask_returns_sources_with_temp_chroma(tmp_path, monkeypatch):
    # Arrange: create tiny chunks.jsonl
    chunks_path = tmp_path / "ingested" / "chunks.jsonl"
    rows = [
        {
            "chunk_id": "c1",
            "doc_id": "d1",
            "text": "The quick brown fox jumps over the lazy dog.",
            "metadata": {"source": "dummy1.md", "doc_type": "note"},
            "embedding": None,
        },
        {
            "chunk_id": "c2",
            "doc_id": "d2",
            "text": "Fantasy football draft strategy often prioritizes running backs early.",
            "metadata": {"source": "dummy2.md", "doc_type": "note"},
            "embedding": None,
        },
    ]
    _write_jsonl(chunks_path, rows)

    # Index into temp chroma dir using deterministic test embedder
    chroma_dir = tmp_path / "chroma"
    index_res = index_chroma(
        chunks_jsonl=chunks_path,
        chroma_dir=chroma_dir,
        collection_name=DEFAULT_COLLECTION,
        model_name="__test__",
        batch_size=8,
    )
    assert index_res["indexed"] == 2

    # Point backend at temp chroma + test model
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("CHROMA_COLLECTION", DEFAULT_COLLECTION)
    monkeypatch.setenv("EMBEDDING_MODEL", "__test__")
    monkeypatch.setenv("RETRIEVAL_TOP_K", "3")

    # Import after env set, and clear cached retriever
    from backend import main as backend_main

    backend_main.get_retriever.cache_clear()

    client = TestClient(backend_main.app)

    # Act
    r = client.post("/api/ask", json={"query": "fantasy football draft"})
    assert r.status_code == 200
    data = r.json()

    # Assert
    assert "answer" in data
    assert "sources" in data
    assert isinstance(data["sources"], list)
    assert len(data["sources"]) > 0

    # Ensure at least one hit references our fantasy football chunk
    previews = " ".join(s.get("text_preview", "") for s in data["sources"])
    assert "Fantasy football" in previews or "draft" in previews

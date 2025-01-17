from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@pytest.mark.parametrize("heuristics", [False, True])
def test_entity_ids_stable_and_deterministic(tmp_path: Path, heuristics: bool, monkeypatch):
    # Arrange: synthetic chunks.jsonl with frontmatter-like metadata
    chunks_path = tmp_path / "data" / "ingested" / "chunks.jsonl"
    rows = [
        {
            "chunk_id": "c1",
            "doc_id": "d1",
            "text": "Emmett Hannam works on Swim Analytics at the University of Virginia.",
            "metadata": {
                "source": "doc1.md",
                "doc_type": "note",
                "people": ["Emmett Hannam"],
                "projects": ["Swim Analytics"],
                "tags": ["sports/swimming/analytics"],
                "location": "Charlottesville, VA",
            },
            "embedding": None,
        },
        {
            "chunk_id": "c2",
            "doc_id": "d1",
            "text": "Swim Analytics involves data-driven training.",
            "metadata": {
                "source": "doc1.md",
                "doc_type": "note",
                "people": ["Emmett Hannam"],
                "projects": ["Swim Analytics"],
                "tags": ["sports/swimming/analytics"],
                "location": "Charlottesville, VA",
            },
            "embedding": None,
        },
    ]
    _write_jsonl(chunks_path, rows)

    out1 = tmp_path / "data" / "ingested" / "entity_cards_1.jsonl"
    out2 = tmp_path / "data" / "ingested" / "entity_cards_2.jsonl"

    # Act: run extraction twice
    from scripts.extract_entities import main as extract_main

    # Simulate CLI args
    monkeypatch.setenv("PYTHONPATH", str(Path.cwd()))
    monkeypatch.setattr(
        "sys.argv",
        [
            "extract_entities.py",
            "--chunks",
            str(chunks_path),
            "--out",
            str(out1),
        ]
        + (["--heuristics"] if heuristics else []),
    )
    extract_main()

    monkeypatch.setattr(
        "sys.argv",
        [
            "extract_entities.py",
            "--chunks",
            str(chunks_path),
            "--out",
            str(out2),
        ]
        + (["--heuristics"] if heuristics else []),
    )
    extract_main()

    # Assert: outputs are identical line-by-line (deterministic ordering + stable UUIDv5)
    t1 = out1.read_text(encoding="utf-8")
    t2 = out2.read_text(encoding="utf-8")
    assert t1 == t2
    assert "entity_id" in t1
    assert "Emmett Hannam" in t1


def test_entities_search_endpoint(tmp_path: Path, monkeypatch):
    # Arrange: build entity_cards.jsonl (minimal) and index into tmp_path chroma
    cards_path = tmp_path / "data" / "ingested" / "entity_cards.jsonl"
    cards = [
        {
            "entity_id": "11111111-1111-1111-1111-111111111111",
            "entity_name": "Emmett Hannam",
            "entity_type": "person",
            "aliases": ["Emmett Hannam"],
            "taxonomy": ["people"],
            "tags": ["sports/swimming/analytics"],
            "metadata": {"source": "doc1.md", "doc_type": "note"},
        },
        {
            "entity_id": "22222222-2222-2222-2222-222222222222",
            "entity_name": "Swim Analytics",
            "entity_type": "project",
            "aliases": ["Swim Analytics"],
            "taxonomy": ["projects", "sports", "swimming", "analytics"],
            "tags": ["sports/swimming/analytics"],
            "metadata": {"source": "doc1.md", "doc_type": "note"},
        },
    ]
    _write_jsonl(cards_path, cards)

    chroma_dir = tmp_path / "data" / "chroma"

    # Index entity cards using deterministic embedder
    monkeypatch.setenv("EMBEDDER_MODEL", "__test__")
    monkeypatch.setenv("CHROMA_DIR", str(chroma_dir))
    monkeypatch.setenv("ENTITY_CARDS_COLLECTION", "entity_cards")

    from scripts.index_entity_cards import main as index_main

    monkeypatch.setattr(
        "sys.argv",
        [
            "index_entity_cards.py",
            "--chroma_dir",
            str(chroma_dir),
            "--collection",
            "entity_cards",
            "--entity_cards",
            str(cards_path),
            "--embedder_model",
            "__test__",
        ],
    )
    index_main()

    # Act: call endpoint
    client = TestClient(app)
    r = client.post("/api/entities/search", json={"query": "swimming analytics", "top_k": 5})
    assert r.status_code == 200
    data = r.json()
    assert "entities" in data
    assert len(data["entities"]) >= 1
    # Should surface Swim Analytics or Emmett Hannam deterministically
    names = [e["entity_name"] for e in data["entities"]]
    assert any("Swim Analytics" == n or "Emmett Hannam" == n for n in names)

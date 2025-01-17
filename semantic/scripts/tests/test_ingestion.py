from __future__ import annotations

from scripts.ingestion import (
    chunk_text_deterministic,
    parse_frontmatter_md,
    build_document_dict,
    build_chunk_metadata,
)
from pathlib import Path


def test_chunker_determinism_same_input_same_chunks():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 50  # 1300 chars
    a = chunk_text_deterministic(text, chunk_size=200, chunk_overlap=50)
    b = chunk_text_deterministic(text, chunk_size=200, chunk_overlap=50)
    assert a == b
    assert len(a) > 1
    # Overlap check (basic): end of first should match start region of second
    assert a[0][-50:] == a[1][:50]


def test_frontmatter_parsing_populates_metadata_fields():
    md = """---
doc_type: note
source: local/test.md
created_at: "2026-01-01T00:00:00Z"
tags: [alpha, beta]
people: "Emmett, Jonah"
projects:
  - NotesHub
location: Charlottesville, VA
time_start: "2025-12-31T23:00:00Z"
time_end: "2026-01-01T01:00:00Z"
---
# Hello

This is the body.
"""
    meta, body = parse_frontmatter_md(md)
    assert meta["doc_type"] == "note"
    assert "This is the body." in body

    # build_document_dict uses path only for inference/fallbacks; provide a dummy
    path = Path("data/docs/test.md")
    doc = build_document_dict(path, meta)
    chunk_md = build_chunk_metadata(doc, meta)

    assert chunk_md["doc_type"] == "note"
    assert chunk_md["source"] == "local/test.md"
    assert chunk_md["created_at"] == "2026-01-01T00:00:00Z"
    assert chunk_md["location"] == "Charlottesville, VA"
    assert chunk_md["time_start"] == "2025-12-31T23:00:00Z"
    assert chunk_md["time_end"] == "2026-01-01T01:00:00Z"
    assert chunk_md["tags"] == ["alpha", "beta"]
    assert chunk_md["people"] == ["Emmett", "Jonah"]
    assert chunk_md["projects"] == ["NotesHub"]

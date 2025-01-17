# backend/tests/test_llm_packing.py
from __future__ import annotations

from backend.llm import pack_context_from_citations


def test_pack_context_deterministic_ordering() -> None:
    citations = [
        {
            "id": 2,
            "source": "b.md",
            "doc_type": "note",
            "chunks_used": 1,
            "best_distance": 0.2,
            "excerpt": "B excerpt",
            "chunk_ids": ["c9", "c1"],
        },
        {
            "id": 1,
            "source": "a.md",
            "doc_type": "doc",
            "chunks_used": 2,
            "best_distance": 0.1,
            "excerpt": "A excerpt",
            "chunk_ids": ["c2"],
        },
    ]

    out1 = pack_context_from_citations(citations, char_budget=2000)
    out2 = pack_context_from_citations(list(reversed(citations)), char_budget=2000)
    assert out1 == out2

    # Ensure [1] comes before [2]
    assert out1.find("[1]") < out1.find("[2]")


def test_pack_context_respects_budget() -> None:
    citations = [
        {
            "id": 1,
            "source": "a.md",
            "doc_type": "doc",
            "chunks_used": 2,
            "best_distance": 0.1,
            "excerpt": "X" * 5000,
            "chunk_ids": ["c2"],
        }
    ]
    out = pack_context_from_citations(citations, char_budget=400)
    assert len(out) <= 420  # small slack for header/ellipsis behavior
    assert "CONTEXT" in out
    assert "[1]" in out

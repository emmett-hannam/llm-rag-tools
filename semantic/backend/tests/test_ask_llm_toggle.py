# backend/tests/test_ask_llm_toggle.py
from __future__ import annotations

import os
from typing import Any, Dict, List

from fastapi.testclient import TestClient


class StubRetriever:
    def ask(self, query: str) -> Dict[str, Any]:
        return {
            "answer": "(placeholder)",
            "sources": [
                {"source": "data/docs/a.md", "score": 0.5, "excerpt": "alpha"},
            ],
            "citations": [
                {
                    "id": 1,
                    "source": "data/docs/a.md",
                    "doc_type": "note",
                    "chunks_used": 1,
                    "best_distance": 0.12,
                    "excerpt": "alpha excerpt",
                    "chunk_ids": ["chunk-1"],
                }
            ],
        }


def test_api_ask_uses_placeholder_when_llm_disabled(monkeypatch: Any) -> None:
    monkeypatch.setenv("OLLAMA_ENABLED", "0")
    from backend import main as mainmod

    mainmod.retriever = StubRetriever()

    client = TestClient(mainmod.app)
    r = client.post("/api/ask", json={"query": "hello"})
    assert r.status_code == 200
    data = r.json()
    assert data["answer"].startswith("(placeholder)")
    assert data["citations"][0]["id"] == 1


def test_api_ask_uses_mock_llm_when_enabled(monkeypatch: Any) -> None:
    monkeypatch.setenv("OLLAMA_ENABLED", "1")
    monkeypatch.setenv("OLLAMA_MODEL", "unit-test-model")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")

    from backend import main as mainmod

    mainmod.retriever = StubRetriever()

    def fake_llm_generate(query: str, packed_context: str, citations: List[Dict[str, Any]]) -> str:
        # ensure citations preserved for prompt packer usage
        assert "[1]" in packed_context
        assert citations and citations[0]["id"] == 1
        return "Grounded answer [1]."

    mainmod.llm_generate = fake_llm_generate

    client = TestClient(mainmod.app)
    r = client.post("/api/ask", json={"query": "hello"})
    assert r.status_code == 200
    data = r.json()
    assert data["answer"] == "Grounded answer [1]."
    assert data["citations"][0]["id"] == 1
    assert data["meta"]["llm"]["enabled"] is True

# PATH: backend/llm.py
from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence, Union

import requests

# NOTE: tests import this symbol directly
#   from backend.llm import pack_context_from_citations


def pack_context_from_citations(
    citations: Union[Sequence[Dict[str, Any]], Dict[str, Any]],
    *,
    char_budget: int = 5000,
) -> str:
    """
    Backward-compatible packer used by tests.

    Expected properties (per failing tests):
      - contains the word "CONTEXT"
      - includes citation ids like [1], [2]
      - deterministic ordering by citation id (ascending)
      - respects char_budget with small slack and ellipsis
    """
    # Normalize input
    if isinstance(citations, dict):
        items = citations.get("citations") or citations.get("sources") or []
        if not isinstance(items, list):
            items = []
    else:
        items = list(citations)

    # Deterministic sort by numeric id, then source
    def _key(c: Dict[str, Any]) -> tuple:
        cid = c.get("id")
        try:
            cidn = int(cid)
        except Exception:
            cidn = 10**9
        return (cidn, str(c.get("source") or ""))

    items_sorted = sorted([c for c in items if isinstance(c, dict)], key=_key)

    lines: List[str] = []
    lines.append("CONTEXT")
    lines.append("")

    for c in items_sorted:
        cid = c.get("id")
        try:
            cidn = int(cid)
        except Exception:
            # If no id, skip (tests rely on [1]/[2])
            continue

        source = str(c.get("source") or "")
        doc_type = str(c.get("doc_type") or "")
        best = c.get("best_distance", c.get("score", None))
        excerpt = str(c.get("excerpt") or "")
        chunk_ids = c.get("chunk_ids") or c.get("chunks") or []

        header = f"[{cidn}] {source}"
        if doc_type:
            header += f" | doc_type: {doc_type}"
        if best is not None:
            header += f" | best_distance: {best}"
        lines.append(header)

        if chunk_ids and isinstance(chunk_ids, list):
            lines.append("Chunk IDs: " + ", ".join([str(x) for x in chunk_ids[:8]]))

        if excerpt:
            lines.append("Excerpt: " + excerpt)

        lines.append("")

        packed_now = "\n".join(lines)
        if len(packed_now) > char_budget:
            return packed_now[:char_budget].rstrip() + "\n…"

    packed = "\n".join(lines).strip()
    if len(packed) <= char_budget:
        return packed
    return packed[:char_budget].rstrip() + "\n…"

def _ollama_base_url() -> str:
    return (os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_URL") or "http://localhost:11434").rstrip("/")


def _ollama_url() -> str:
    # tests may set OLLAMA_HOST; Step 5 used OLLAMA_URL
    return os.getenv("OLLAMA_URL") or os.getenv("OLLAMA_HOST") or "http://localhost:11434"


def generate_grounded_answer(query: str, packed_context: str) -> str:
    """
    Local-only grounded generation via Ollama HTTP API.
    Tests must pass without Ollama running; caller is responsible for toggling.
    """
    model = os.getenv("OLLAMA_MODEL", "llama3")
    url = _ollama_base_url() + "/api/generate"


    system = (
        "You are a grounded assistant. Use ONLY the provided context. "
        "If the context is insufficient, say so. "
        "Cite sources using [id] markers exactly as given in context when applicable."
    )

    prompt = f"{system}\n\n{packed_context}\n\nQUESTION:\n{query}\n\nANSWER:"

    resp = requests.post(url, json={"model": model, "prompt": prompt, "stream": False}, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return (data.get("response") or "").strip()

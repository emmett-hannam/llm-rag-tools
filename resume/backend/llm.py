from __future__ import annotations

import os
import textwrap
from dataclasses import asdict
from typing import List, Optional

import requests


def _env(name: str, default: str) -> str:
    v = os.getenv(name)
    return v if v not in (None, "") else default


def build_context(matches: list, max_chars: int = 6000) -> str:
    """
    Format retrieved matches into a prompt-friendly context.
    Expects each match to have: source, score, snippet (attrs or dict keys).
    Uses a simple char cap to avoid oversized prompts.
    """
    chunks: List[str] = []
    used = 0

    header = "Retrieved context (use this to answer, cite sources by name when relevant):\n"
    chunks.append(header)
    used += len(header)

    for i, m in enumerate(matches, start=1):
        # support dicts, pydantic models, dataclasses, or simple objects
        if isinstance(m, dict):
            source = str(m.get("source", "unknown"))
            score = float(m.get("score", 0.0))
            snippet = str(m.get("snippet", ""))
        else:
            source = str(getattr(m, "source", "unknown"))
            score = float(getattr(m, "score", 0.0))
            snippet = str(getattr(m, "snippet", ""))

        block = textwrap.dedent(
            f"""
            [#{i}] source: {source}
            score: {score:.3f}
            snippet:
            {snippet.strip()}
            """
        ).strip() + "\n\n"

        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 200:
                chunks.append(block[:remaining])
                used += remaining
            break

        chunks.append(block)
        used += len(block)

    return "".join(chunks).strip()


def generate_answer(query: str, context: str) -> str:
    """
    Local LLM wrapper.
    Provider is selected via env var:
      LLM_PROVIDER=ollama (default)

    Ollama env vars:
      OLLAMA_URL=http://127.0.0.1:11434
      OLLAMA_MODEL=llama3.2:3b
    """
    provider = _env("LLM_PROVIDER", "ollama").lower().strip()

    if provider != "ollama":
        raise RuntimeError(
            f"Unsupported LLM_PROVIDER={provider}. Only 'ollama' is implemented in Step 5."
        )

    ollama_url = _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    model = _env("OLLAMA_MODEL", "llama3.2:3b")

    prompt = textwrap.dedent(
        f"""
        You are a helpful assistant. Answer the user's question using ONLY the retrieved context.
        If the context does not contain enough information, say what is missing and suggest what to ingest.
        Keep the answer clear and grounded. Avoid making up details.

        USER QUESTION:
        {query}

        {context}

        ANSWER:
        """
    ).strip()

    try:
        r = requests.post(
            f"{ollama_url}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 220,     # cap output tokens
                    "temperature": 0.2,     # keep it deterministic-ish
                },
            },
            timeout=120,
        )
    except requests.RequestException as e:
        raise RuntimeError(
            f"Could not reach Ollama at {ollama_url}. Is it running? "
            f"Start it and ensure OLLAMA_URL is correct. Underlying error: {e}"
        ) from e

    if r.status_code != 200:
        raise RuntimeError(
            f"Ollama returned HTTP {r.status_code}: {r.text[:500]}"
        )

    data = r.json()
    # Ollama /api/generate returns {"response": "...", ...}
    out = (data.get("response") or "").strip()
    if not out:
        raise RuntimeError("Ollama returned an empty response.")
    return out


def llm_identity() -> dict:
    """Optional helper for meta/debug."""
    return {
        "provider": _env("LLM_PROVIDER", "ollama").lower().strip(),
        "ollama_url": _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"),
        "ollama_model": _env("OLLAMA_MODEL", "llama3.2:3b"),
    }

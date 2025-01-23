from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests


def build_prompt(query: str, contexts: List[Dict[str, Any]]) -> str:
    header = (
        "You are a careful summarizer. Answer the user's question using ONLY the provided context.\n"
        "If the context is insufficient, say so plainly.\n"
        "Write a concise answer (2–3 sentences, under 100 words).\n"
        "At the end, include minimal citations in this format: [source | section | chunk_id]\n"
    )

    packed = []
    for i, c in enumerate(contexts, start=1):
        packed.append(
            "CONTEXT {i}:\n"
            "source: {src}\n"
            "section: {sec}\n"
            "chunk_id: {cid}\n"
            "text:\n{txt}\n".format(
                i=i,
                src=c.get("source", ""),
                sec=c.get("section", ""),
                cid=c.get("chunk_id", ""),
                txt=c.get("text", ""),
            )
        )

    return f"{header}\nQUESTION:\n{query}\n\n" + "\n---\n".join(packed)


def ollama_generate(prompt: str, model: str, host: str = "http://127.0.0.1:11434", num_predict: int = 120) -> str:
    """
    Non-streaming. Returns full response text.
    """
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": num_predict},
    }

    r = requests.post(url, json=payload, timeout=180)
    r.raise_for_status()
    obj = r.json()
    return (obj.get("response") or "").strip()


def ollama_generate_stream(prompt: str, model: str, host: str = "http://127.0.0.1:11434", num_predict: int = 120):
    """
    Streaming (NDJSON). Yields text chunks.
    """
    url = host.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"num_predict": num_predict},
    }

    # IMPORTANT: stream=True and iter_lines() for NDJSON
    with requests.post(url, json=payload, stream=True, timeout=180) as r:
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            chunk = obj.get("response", "")
            if chunk:
                yield chunk

            if obj.get("done", False):
                break


def summarize_with_ollama(
    query: str,
    contexts: List[Dict[str, Any]],
    model: Optional[str] = None,
    host: Optional[str] = None,
    num_predict: int = 200,
) -> str:
    model = model or os.getenv("OLLAMA_MODEL", "llama3.1:latest")
    host = host or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    prompt = build_prompt(query, contexts)
    return ollama_generate(prompt=prompt, model=model, host=host, num_predict=num_predict)


def summarize_with_ollama_stream(
    query: str,
    contexts: List[Dict[str, Any]],
    model: str,
    host: str = "http://127.0.0.1:11434",
    num_predict: int = 200,
):
    prompt = build_prompt(query, contexts)
    yield from ollama_generate_stream(prompt=prompt, model=model, host=host, num_predict=num_predict)


if __name__ == "__main__":
    # Minimal streaming sanity test (should print immediately)
    for chunk in ollama_generate_stream(
        prompt="Say hello one word at a time.",
        model="llama3.1:latest",
        host="http://127.0.0.1:11434",
        num_predict=60,
    ):
        print(chunk, end="", flush=True)
    print()

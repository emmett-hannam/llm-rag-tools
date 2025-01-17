from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Sequence

import numpy as np

# Backward-compat: older modules/tests import this name
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Embedder:
    model_name: str
    dim: int
    embed: Callable[[Sequence[str]], List[List[float]]]

    # Backward-compat: older code expects embed_texts()
    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        return self.embed(texts)


def _test_embed(texts: Sequence[str], dim: int = 16) -> List[List[float]]:
    """
    Deterministic, network-free embedder for tests.
    Produces a stable vector based on character codes.
    """
    out: List[List[float]] = []
    for t in texts:
        v = np.zeros((dim,), dtype=np.float32)
        for i, ch in enumerate(t.encode("utf-8", errors="ignore")):
            v[i % dim] += float(ch)
        norm = float(np.linalg.norm(v)) or 1.0
        out.append((v / norm).tolist())
    return out


def get_embedder(model_name: str) -> Embedder:
    """
    Centralized embedder factory.

    - "__test__": deterministic embedder for pytest
    - otherwise: sentence-transformers (local model name)
    """
    if model_name == "__test__":
        return Embedder(model_name="__test__", dim=16, embed=lambda xs: _test_embed(xs, dim=16))

    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer(model_name)
    dim = int(model.get_sentence_embedding_dimension())

    def _embed(texts: Sequence[str]) -> List[List[float]]:
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return vectors.tolist()

    return Embedder(model_name=model_name, dim=dim, embed=_embed)

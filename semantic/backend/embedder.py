# PATH: backend/embedder.py
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from typing import List, Protocol

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


class Embedder(Protocol):
    def embed(self, texts: List[str]) -> List[List[float]]: ...


@dataclass(frozen=True)
class _DeterministicTestEmbedder:
    """
    Deterministic, network-free embedder used by tests.
    Produces stable vectors from text via hashing.
    """

    dim: int = 64

    def embed(self, texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            h = sha256((t or "").encode("utf-8")).digest()
            # Expand hash bytes to dim floats in [0,1)
            vals = []
            i = 0
            while len(vals) < self.dim:
                b = h[i % len(h)]
                vals.append(b / 255.0)
                i += 1
            out.append(vals)
        return out


@dataclass(frozen=True)
class _SentenceTransformersEmbedder:
    model: "SentenceTransformer"

    def embed(self, texts: List[str]) -> List[List[float]]:
        # normalize_embeddings=True helps cosine distance consistency
        vecs = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.tolist()


@lru_cache(maxsize=8)
def get_embedder(model_name: str) -> Embedder:
    """
    Factory used across indexing + query endpoints.

    Special model:
      - "__test__" => deterministic local embedder (no downloads)
    """
    if model_name == "__test__":
        return _DeterministicTestEmbedder()

    if SentenceTransformer is None:
        raise RuntimeError(
            "sentence-transformers is not available. "
            "Install dependencies (pip install -r requirements.txt) or use EMBEDDER_MODEL=__test__."
        )

    model = SentenceTransformer(model_name)
    return _SentenceTransformersEmbedder(model=model)

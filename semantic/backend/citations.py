from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from backend.schemas import Citation, SourceChunk


@dataclass(frozen=True)
class CitationConfig:
    max_excerpt_chars: int = 420
    max_previews_per_doc: int = 4


def _truncate(s: str, max_chars: int) -> str:
    s = " ".join(s.split())
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def format_citations(sources: List[SourceChunk], cfg: CitationConfig | None = None) -> List[Citation]:
    """
    Group chunk-level sources by doc_id into document-level citations.
    """
    cfg = cfg or CitationConfig()

    grouped: Dict[str, List[SourceChunk]] = {}
    for s in sources:
        grouped.setdefault(s.doc_id, []).append(s)

    citations: List[Citation] = []
    for doc_id, chunks in grouped.items():
        chunks_sorted = sorted(chunks, key=lambda x: x.score)
        best = chunks_sorted[0]
        previews = [c.text_preview for c in chunks_sorted[: cfg.max_previews_per_doc]]
        excerpt = _truncate(" ".join(previews), cfg.max_excerpt_chars)

        citations.append(
            Citation(
                doc_id=doc_id,
                source=best.source,
                doc_type=best.doc_type,
                chunks_used=len(chunks),
                best_score=min(c.score for c in chunks),
                excerpt=excerpt,
            )
        )

    # Stable ordering: best docs first
    citations.sort(key=lambda c: c.best_score)
    return citations

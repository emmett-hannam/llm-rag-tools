# backend/schemas.py
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from pydantic.aliases import AliasChoices


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)


class SourceChunk(BaseModel):
    """
    Backward-compatible source schema.

    Accepts BOTH:
      - chunk-style:
        {chunk_id, doc_id, source, doc_type, score, text_preview}
      - simple-style:
        {source, score, excerpt}
    """
    chunk_id: Optional[str] = None
    doc_id: Optional[str] = None
    source: str
    doc_type: Optional[str] = None
    score: float

    text_preview: str = Field(
        default="",
        validation_alias=AliasChoices("text_preview", "excerpt"),
    )

    @property
    def excerpt(self) -> str:
        return self.text_preview


class Source(SourceChunk):
    pass


class Citation(BaseModel):
    """
    Backward-compatible citation schema.

    Accepts BOTH:
      - doc-level:
        {id, source, doc_type, chunks_used, best_distance, excerpt, chunk_ids}
      - formatter output:
        {doc_id, source, doc_type, chunks_used, best_score, excerpt}
    """
    id: int = 0
    doc_id: Optional[str] = None

    source: str
    doc_type: str
    chunks_used: int

    best_distance: float = Field(
        default=0.0,
        validation_alias=AliasChoices("best_distance", "best_score"),
    )

    excerpt: str
    chunk_ids: List[str] = Field(default_factory=list)

    # Step 4 compatibility: old code expects attribute `.best_score`
    @property
    def best_score(self) -> float:
        return self.best_distance


class LLMInfo(BaseModel):
    enabled: bool = False
    model: Optional[str] = None
    host: Optional[str] = None
    latency_ms: Optional[int] = None
    error: Optional[str] = None


class Meta(BaseModel):
    request_id: str
    timestamp: datetime
    llm: Optional[LLMInfo] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class AskResponse(BaseModel):
    answer: str
    sources: List[Source] = []
    citations: List[Dict[str, Any]] = []
    meta: Meta


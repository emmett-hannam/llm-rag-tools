# shared/contract.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class AskRequest:
    query: str


@dataclass(frozen=True)
class Source:
    source: str
    score: float
    excerpt: str


@dataclass(frozen=True)
class Citation:
    id: int
    source: str
    doc_type: str
    chunks_used: int
    best_distance: float
    excerpt: str
    chunk_ids: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class LLMInfo:
    enabled: bool = False
    model: Optional[str] = None
    host: Optional[str] = None
    latency_ms: Optional[int] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class Meta:
    request_id: str
    timestamp: datetime
    llm: Optional[LLMInfo] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AskResponse:
    answer: str
    sources: List[Source] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    meta: Meta = field(default_factory=lambda: Meta(request_id="", timestamp=datetime.utcnow()))

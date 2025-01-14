from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class SourceMatch(BaseModel):
    source: str
    score: float
    snippet: str


class Meta(BaseModel):
    request_id: str
    timestamp: str
    # Optional (backward-compatible): do NOT require the frontend to use it.
    llm: Optional[dict] = None


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceMatch]
    meta: Meta


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

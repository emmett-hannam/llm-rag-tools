from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class EntitiesSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=8, ge=1, le=50)


class EntityResult(BaseModel):
    entity_id: str
    entity_name: str
    entity_type: str
    aliases: List[str] = Field(default_factory=list)
    taxonomy: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    score: float
    text_preview: str


class EntitiesSearchResponse(BaseModel):
    entities: List[EntityResult]
    meta: Dict[str, Any]

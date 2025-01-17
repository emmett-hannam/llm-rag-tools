from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class EntityCardMetadata:
    """
    Lightweight, consistent optional metadata attached to entity cards.
    Mirrors the "source/created_at/doc_type" style already used for chunks.
    """

    source: Optional[str] = None
    created_at: Optional[str] = None
    doc_type: Optional[str] = None

    # Optional convenience fields (keep stable + JSON-friendly)
    location: Optional[str] = None
    time_start: Optional[str] = None
    time_end: Optional[str] = None

    # Optional arrays (kept here for completeness; NOT for Chroma metadata)
    people: List[str] = field(default_factory=list)
    projects: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # drop empty lists / None for compact jsonl
        out: Dict[str, Any] = {}
        for k, v in d.items():
            if v is None:
                continue
            if isinstance(v, list) and len(v) == 0:
                continue
            out[k] = v
        return out


@dataclass(frozen=True)
class EntityCard:
    """
    First-class Entity Card record.

    Required:
      - entity_name
      - entity_type (person|project|org|place|concept)
    """

    entity_id: str
    entity_name: str
    entity_type: str

    aliases: List[str] = field(default_factory=list)
    taxonomy: List[str] = field(default_factory=list)  # hierarchy like ["sports","swimming","analytics"]
    tags: List[str] = field(default_factory=list)

    metadata: Optional[EntityCardMetadata] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "entity_id": self.entity_id,
            "entity_name": self.entity_name,
            "entity_type": self.entity_type,
            "aliases": list(self.aliases),
            "taxonomy": list(self.taxonomy),
            "tags": list(self.tags),
        }
        if self.metadata is not None:
            d["metadata"] = self.metadata.to_dict()
        return d


@dataclass(frozen=True)
class EntitiesSearchRequest:
    query: str
    top_k: Optional[int] = None


@dataclass(frozen=True)
class EntitiesSearchResult:
    entity_id: str
    entity_name: str
    entity_type: str
    aliases: List[str]
    taxonomy: List[str]
    tags: List[str]
    score: float
    text_preview: str


@dataclass(frozen=True)
class EntitiesSearchResponse:
    entities: List[EntitiesSearchResult]
    meta: Dict[str, Any]

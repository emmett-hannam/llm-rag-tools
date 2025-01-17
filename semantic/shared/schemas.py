from __future__ import annotations

"""
Shared schemas (minimal, stable shapes).

These definitions are intentionally dependency-free so they can be imported by
any layer (backend, scripts, etc.) without bringing in FastAPI/Pydantic.

All timestamps are ISO-8601 strings (UTC recommended).
"""

from typing import List, Literal, Optional, TypedDict


DocType = Literal[
    "note",
    "web",
    "pdf",
    "md",
    "txt",
    "email",
    "transcript",
    "image",
    "other",
]


class Document(TypedDict, total=False):
    # identity
    doc_id: str
    title: str

    # required minimal schema fields
    doc_type: DocType
    created_at: str
    source: str

    # time & place
    time_start: Optional[str]
    time_end: Optional[str]
    location: Optional[str]

    # associations
    people: List[str]
    projects: List[str]
    tags: List[str]

    # content
    content: str


class ChunkMetadata(TypedDict, total=False):
    # linkage
    doc_id: str

    # required minimal schema fields
    doc_type: DocType
    created_at: str
    source: str

    # time & place
    time_start: Optional[str]
    time_end: Optional[str]
    location: Optional[str]

    # associations
    people: List[str]
    projects: List[str]
    tags: List[str]


class Chunk(TypedDict, total=False):
    # identity
    chunk_id: str
    doc_id: str

    # content
    text: str

    # provenance
    metadata: ChunkMetadata

    # optional positioning helpers
    order: Optional[int]
    start_char: Optional[int]
    end_char: Optional[int]


class EntityCard(TypedDict, total=False):
    # identity
    entity_id: str
    entity_type: Literal["person", "project", "place", "org", "tag", "other"]
    name: str

    # optional enrichment
    description: Optional[str]
    aliases: List[str]

    # associations
    tags: List[str]
    projects: List[str]
    people: List[str]

    # provenance
    created_at: str
    source: str

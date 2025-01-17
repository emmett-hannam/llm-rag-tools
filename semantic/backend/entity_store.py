from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import chromadb

from backend.anchoring import split_joined
from backend.entities_render import preview_from_content


@dataclass(frozen=True)
class EntitySearchHit:
    entity_id: str
    entity_name: str
    entity_type: str
    aliases: List[str]
    taxonomy: List[str]
    tags: List[str]
    score: float
    content: str

    def preview(self) -> str:
        return preview_from_content(self.content)


class EntityCardStore:
    def __init__(self, *, chroma_dir: str, collection: str = "entity_cards") -> None:
        self._client = chromadb.PersistentClient(path=chroma_dir)
        self._col = self._client.get_or_create_collection(name=collection)

    def search(self, *, query_embedding: List[float], top_k: int = 8) -> List[EntitySearchHit]:
        res = self._col.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        hits: List[EntitySearchHit] = []
        for doc, md, dist in zip(docs, metas, dists):
            md = md or {}
            hits.append(
                EntitySearchHit(
                    entity_id=str(md.get("entity_id") or ""),
                    entity_name=str(md.get("entity_name") or ""),
                    entity_type=str(md.get("entity_type") or ""),
                    aliases=split_joined(str(md.get("aliases") or "")),
                    taxonomy=split_joined(str(md.get("taxonomy") or "")),
                    tags=split_joined(str(md.get("tags") or "")),
                    score=float(dist),
                    content=str(doc or ""),
                )
            )
        return hits

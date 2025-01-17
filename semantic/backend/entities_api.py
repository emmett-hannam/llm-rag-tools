from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends

from backend.embedder import get_embedder
from backend.entity_store import EntityCardStore
from backend.entities_schemas import EntitiesSearchRequest, EntitiesSearchResponse, EntityResult

router = APIRouter()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_entity_store() -> EntityCardStore:
    chroma_dir = os.getenv("CHROMA_DIR", "data/chroma")
    collection = os.getenv("ENTITY_CARDS_COLLECTION", "entity_cards")
    return EntityCardStore(chroma_dir=chroma_dir, collection=collection)


@router.post("/api/entities/search", response_model=EntitiesSearchResponse)
def entities_search(req: EntitiesSearchRequest, store: EntityCardStore = Depends(get_entity_store)) -> EntitiesSearchResponse:
    model_name = os.getenv("EMBEDDER_MODEL", "all-MiniLM-L6-v2")
    embedder = get_embedder(model_name)

    top_k = int(req.top_k or 8)
    q_emb = embedder.embed([req.query])[0]

    hits = store.search(query_embedding=q_emb, top_k=top_k)

    entities = [
        EntityResult(
            entity_id=h.entity_id,
            entity_name=h.entity_name,
            entity_type=h.entity_type,
            aliases=h.aliases,
            taxonomy=h.taxonomy,
            tags=h.tags,
            score=h.score,
            text_preview=h.preview(),
        )
        for h in hits
        if h.entity_id
    ]

    return EntitiesSearchResponse(
        entities=entities,
        meta={
            "timestamp": _utc_now_iso(),
            "top_k": top_k,
            "collection": os.getenv("ENTITY_CARDS_COLLECTION", "entity_cards"),
        },
    )

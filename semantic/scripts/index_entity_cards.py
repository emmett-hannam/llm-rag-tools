from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb

from backend.anchoring import join_list
from backend.entities_render import render_entity_card_content
from backend.embedder import get_embedder  # must exist from Step 4/5
from shared.entities import EntityCard


def _iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _to_entity_card(d: Dict[str, Any]) -> EntityCard:
    # minimal parse for indexing; shared.entities.EntityCard expects full fields
    meta = d.get("metadata")
    return EntityCard(
        entity_id=d["entity_id"],
        entity_name=d["entity_name"],
        entity_type=d["entity_type"],
        aliases=list(d.get("aliases") or []),
        taxonomy=list(d.get("taxonomy") or []),
        tags=list(d.get("tags") or []),
        metadata=None if meta is None else None,  # keep metadata only for rendering via dict below
    )


def _scalar_metadata(d: Dict[str, Any]) -> Dict[str, Any]:
    """
    Chroma metadata must be scalar types only.
    Store joined strings for list fields.
    """
    return {
        "entity_id": d.get("entity_id", ""),
        "entity_name": d.get("entity_name", ""),
        "entity_type": d.get("entity_type", ""),
        "aliases": join_list(list(d.get("aliases") or [])),
        "taxonomy": join_list(list(d.get("taxonomy") or [])),
        "tags": join_list(list(d.get("tags") or [])),
        "source": (d.get("metadata") or {}).get("source", "") if isinstance(d.get("metadata"), dict) else "",
        "created_at": (d.get("metadata") or {}).get("created_at", "") if isinstance(d.get("metadata"), dict) else "",
        "doc_type": (d.get("metadata") or {}).get("doc_type", "") if isinstance(d.get("metadata"), dict) else "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Index entity_cards.jsonl into persistent Chroma collection.")
    parser.add_argument("--chroma_dir", default="data/chroma", help="Persistent Chroma directory (same as chunks).")
    parser.add_argument("--collection", default="entity_cards", help="Chroma collection name for entity cards.")
    parser.add_argument("--entity_cards", default="data/ingested/entity_cards.jsonl", help="Path to entity_cards.jsonl")
    parser.add_argument(
        "--embedder_model",
        default=os.getenv("EMBEDDER_MODEL", "all-MiniLM-L6-v2"),
        help="SentenceTransformer model (or __test__ for deterministic tests).",
    )
    args = parser.parse_args()

    cards_path = Path(args.entity_cards)
    if not cards_path.exists():
        raise SystemExit(f"Missing entity cards file: {cards_path}")

    chroma_dir = Path(args.chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    col = client.get_or_create_collection(name=args.collection)

    embedder = get_embedder(args.embedder_model)

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []

    for row in _iter_jsonl(cards_path):
        ec = _to_entity_card(row)
        content = render_entity_card_content(
            entity_name=ec.entity_name,
            entity_type=ec.entity_type,
            aliases=list(row.get("aliases") or []),
            taxonomy=list(row.get("taxonomy") or []),
            tags=list(row.get("tags") or []),
            metadata=row.get("metadata") if isinstance(row.get("metadata"), dict) else None,
        )

        ids.append(row["entity_id"])
        documents.append(content)
        metadatas.append(_scalar_metadata(row))

    # batch embed
    embeddings = embedder.embed(documents)

    col.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    print(f"Indexed {len(ids)} entity cards into Chroma: {args.chroma_dir} / {args.collection}")


if __name__ == "__main__":
    # Ensure backend/ and shared/ are importable when running as a script.
    if os.getcwd() not in os.sys.path:
        os.sys.path.insert(0, os.getcwd())
    main()

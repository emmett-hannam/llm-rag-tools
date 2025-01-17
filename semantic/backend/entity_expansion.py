from __future__ import annotations

from typing import List, Optional

from backend.entity_store import EntitySearchHit


def build_entity_preface(hits: List[EntitySearchHit], max_chars: int = 450) -> str:
    """
    Safe, bounded "entity context preface" for /api/ask context packing.
    This does NOT add new facts; it only surfaces anchored entity labels.
    """
    if not hits:
        return ""

    parts: List[str] = []
    for h in hits[:5]:
        tax = " > ".join([t for t in h.taxonomy if t]) if h.taxonomy else ""
        line = f"- {h.entity_name} ({h.entity_type})"
        if tax:
            line += f" [{tax}]"
        parts.append(line)

    preface = "Entity context (anchored labels):\n" + "\n".join(parts)
    preface = preface.strip()

    if len(preface) <= max_chars:
        return preface

    return preface[: max_chars - 1].rstrip() + "…"

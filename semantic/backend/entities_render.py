from __future__ import annotations

from typing import Dict, List, Optional

from backend.anchoring import join_list


def render_entity_card_content(
    *,
    entity_name: str,
    entity_type: str,
    aliases: List[str],
    taxonomy: List[str],
    tags: List[str],
    metadata: Optional[Dict] = None,
) -> str:
    """
    Render a compact but information-rich text used for embeddings + previews.
    Keep deterministic ordering.
    """
    lines: List[str] = []
    lines.append(f"Entity: {entity_name}")
    lines.append(f"Type: {entity_type}")

    if aliases:
        lines.append(f"Aliases: {join_list(aliases)}")
    if taxonomy:
        lines.append("Taxonomy: " + " > ".join([t.strip() for t in taxonomy if t and t.strip()]))
    if tags:
        lines.append(f"Tags: {join_list(tags)}")

    if metadata:
        src = metadata.get("source")
        dt = metadata.get("doc_type")
        created = metadata.get("created_at")
        loc = metadata.get("location")
        if src:
            lines.append(f"Source: {src}")
        if dt:
            lines.append(f"DocType: {dt}")
        if created:
            lines.append(f"CreatedAt: {created}")
        if loc:
            lines.append(f"Location: {loc}")

    return "\n".join(lines).strip()


def preview_from_content(content: str, max_chars: int = 240) -> str:
    s = content.strip().replace("\n", " • ")
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"

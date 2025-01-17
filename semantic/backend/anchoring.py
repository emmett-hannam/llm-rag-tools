from __future__ import annotations

import re
import string
import uuid
from typing import Iterable, List, Tuple

_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})


def normalize_name(name: str) -> str:
    """
    Stable normalization:
      - casefold
      - strip punctuation (to spaces)
      - collapse whitespace
    """
    if name is None:
        return ""
    s = name.casefold()
    s = s.translate(_PUNCT_TABLE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def stable_entity_id(entity_type: str, canonical_name: str) -> str:
    """
    UUIDv5 based on (entity_type + canonical_name), stable across re-runs.
    """
    key = f"{normalize_name(entity_type)}::{normalize_name(canonical_name)}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def uniq_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for x in items:
        nx = normalize_name(x)
        if not nx:
            continue
        if nx in seen:
            continue
        seen.add(nx)
        out.append(x.strip())
    return out


def join_list(values: List[str]) -> str:
    """
    Deterministic join for Chroma metadata (scalar-only).
    """
    if not values:
        return ""
    # normalize only for sorting stability; keep original casing in content/snippets elsewhere
    normalized: List[Tuple[str, str]] = [(normalize_name(v), v.strip()) for v in values if v and v.strip()]
    normalized.sort(key=lambda t: t[0])
    return " | ".join([v for _, v in normalized])


def split_joined(value: str) -> List[str]:
    if not value:
        return []
    parts = [p.strip() for p in value.split("|")]
    return [p for p in parts if p]

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


# -------------------------
# Types (lightweight, local)
# -------------------------

@dataclass(frozen=True)
class IngestConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200


SUPPORTED_EXTS = {".txt", ".md"}


# -------------------------
# Helpers
# -------------------------

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def file_mtime_iso(path: Path) -> str:
    ts = path.stat().st_mtime
    return utc_iso(datetime.fromtimestamp(ts, tz=timezone.utc))


def stable_uuid_for_path(path: Path) -> str:
    # Deterministic per relative path string (stable across runs/machines if repo layout matches).
    # Using UUIDv5 keeps it reproducible.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(path.as_posix())))


def stable_chunk_id(doc_id: str, chunk_index: int, chunk_text: str) -> str:
    # Deterministic: doc_id + index + content hash
    h = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
    name = f"{doc_id}:{chunk_index}:{h}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def normalize_list(v: Any) -> Optional[List[str]]:
    if v is None:
        return None
    if isinstance(v, list):
        out = []
        for x in v:
            if x is None:
                continue
            out.append(str(x))
        return out or None
    # allow comma-separated
    if isinstance(v, str):
        parts = [p.strip() for p in v.split(",")]
        parts = [p for p in parts if p]
        return parts or None
    return [str(v)]


def parse_frontmatter_md(text: str) -> Tuple[Dict[str, Any], str]:
    """
    If markdown begins with YAML frontmatter, return (metadata, body).
    Otherwise returns ({}, original_text).
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text

    raw = m.group(1)
    meta = yaml.safe_load(raw) or {}
    if not isinstance(meta, dict):
        # ignore weird YAML that isn't a mapping
        meta = {}

    body = text[m.end() :]
    return meta, body


def infer_doc_type(path: Path, meta: Dict[str, Any]) -> str:
    # Allow explicit override in frontmatter
    if isinstance(meta.get("doc_type"), str) and meta["doc_type"].strip():
        return meta["doc_type"].strip()

    # Otherwise infer
    if path.suffix.lower() == ".md":
        return "markdown"
    if path.suffix.lower() == ".txt":
        return "text"
    return "note"


def build_document_dict(path: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    # Minimal Document fields; keep compatible with your shared schema expectations:
    # id, doc_type, created_at, source, text
    # (If your shared Document has different fields, keep these keys anyway; chunks carry what matters.)

    created_at = meta.get("created_at")
    if isinstance(created_at, str) and created_at.strip():
        created_at_iso = created_at.strip()
    else:
        created_at_iso = file_mtime_iso(path)

    source = meta.get("source")
    if not (isinstance(source, str) and source.strip()):
        # Default to repo-relative path
        source = str(path.as_posix())

    doc_id = meta.get("id")
    if not (isinstance(doc_id, str) and doc_id.strip()):
        doc_id = stable_uuid_for_path(path)

    return {
        "id": doc_id,
        "doc_type": infer_doc_type(path, meta),
        "created_at": created_at_iso,
        "source": source,
    }


def build_chunk_metadata(doc: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    # Keep this aligned with the minimal schema fields you listed:
    # doc_type, created_at, source, time_start, time_end, location, people, projects, tags

    md: Dict[str, Any] = {
        "doc_type": doc.get("doc_type"),
        "created_at": doc.get("created_at"),
        "source": doc.get("source"),
    }

    # Optional fields from frontmatter
    for k in ["time_start", "time_end", "location"]:
        v = meta.get(k)
        if isinstance(v, str) and v.strip():
            md[k] = v.strip()

    md["people"] = normalize_list(meta.get("people"))
    md["projects"] = normalize_list(meta.get("projects"))
    md["tags"] = normalize_list(meta.get("tags"))

    # Remove keys with None to keep JSON clean
    return {k: v for k, v in md.items() if v is not None}


def chunk_text_deterministic(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Deterministic character-based chunking with overlap.
    - No randomness
    - Same input => same chunks
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")

    # Normalize newlines to keep consistent across OS
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if not text:
        return []

    step = chunk_size - chunk_overlap
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start += step
    return chunks


def load_text_file(path: Path) -> Tuple[Dict[str, Any], str]:
    raw = path.read_text(encoding="utf-8")
    meta: Dict[str, Any] = {}
    body = raw

    if path.suffix.lower() == ".md":
        meta, body = parse_frontmatter_md(raw)

    return meta, body


def make_chunks_for_file(path: Path, config: IngestConfig) -> List[Dict[str, Any]]:
    meta, body = load_text_file(path)
    doc = build_document_dict(path, meta)
    md = build_chunk_metadata(doc, meta)

    texts = chunk_text_deterministic(
        body,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    out: List[Dict[str, Any]] = []
    for i, t in enumerate(texts):
        chunk = {
            "id": stable_chunk_id(doc["id"], i, t),
            "document_id": doc["id"],
            "chunk_index": i,
            "text": t,
            "metadata": md,
            "embedding": None,  # explicitly empty for Step 2
        }
        out.append(chunk)

    return out


def iter_supported_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    # Deterministic ordering
    files.sort(key=lambda x: x.as_posix())
    return files

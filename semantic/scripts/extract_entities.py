from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.anchoring import normalize_name, stable_entity_id, uniq_preserve_order
from shared.entities import EntityCard, EntityCardMetadata

# Conservative titlecase phrase extraction (optional heuristic pass)
_CONNECTORS = {"of", "and", "the", "for", "to", "in", "on", "at", "by", "with"}
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
    "your",
}


@dataclass
class RawEntity:
    name: str
    entity_type: str
    source_meta: Dict[str, Any]


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _coerce_list(v: Any) -> List[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    if isinstance(v, str):
        # allow comma-separated frontmatter values
        parts = [p.strip() for p in v.split(",")]
        return [p for p in parts if p]
    return [str(v)]


def _entity_type_precedence(t: str) -> int:
    order = {"person": 0, "project": 1, "org": 2, "place": 3, "concept": 4}
    return order.get(t, 999)


def _emit_sorted_cards(cards: List[EntityCard], out_path: Path) -> None:
    # Deterministic ordering: (entity_type precedence, normalized name)
    cards_sorted = sorted(
        cards,
        key=lambda c: (_entity_type_precedence(c.entity_type), normalize_name(c.entity_name)),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in cards_sorted:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def _extract_from_metadata(md: Dict[str, Any]) -> List[RawEntity]:
    ents: List[RawEntity] = []

    for p in _coerce_list(md.get("people")):
        ents.append(RawEntity(name=p, entity_type="person", source_meta=md))

    for pr in _coerce_list(md.get("projects")):
        ents.append(RawEntity(name=pr, entity_type="project", source_meta=md))

    loc = md.get("location")
    if isinstance(loc, str) and loc.strip():
        ents.append(RawEntity(name=loc.strip(), entity_type="place", source_meta=md))

    # Tags: keep as concept entities (optional, but helpful for taxonomy anchoring)
    for t in _coerce_list(md.get("tags")):
        # Avoid exploding with low-signal tags (single-char, numeric-only)
        if len(t.strip()) < 2:
            continue
        ents.append(RawEntity(name=t.strip(), entity_type="concept", source_meta=md))

    return ents


def _tokenize_titlecase_phrases(text: str) -> List[str]:
    """
    Conservative phrase candidate extractor:
      - sequences of Titlecase words (plus connectors)
      - length 2..4 tokens
      - excludes all-caps tokens and sentence-leading singletons
    """
    if not text or len(text) < 10:
        return []

    # Normalize whitespace; keep original capitalization for phrase extraction
    s = re.sub(r"\s+", " ", text)

    # Candidate tokens: words including apostrophes/hyphens
    tokens = re.findall(r"[A-Za-z][A-Za-z'\-]*", s)
    out: List[str] = []

    buf: List[str] = []

    def flush_buf() -> None:
        nonlocal buf
        if 2 <= len(buf) <= 4:
            phrase = " ".join(buf).strip()
            # reject if all stopwords or too generic
            words = [w.casefold() for w in buf]
            if all(w in _STOPWORDS for w in words):
                buf = []
                return
            out.append(phrase)
        buf = []

    for tok in tokens:
        low = tok.casefold()
        is_connector = low in _CONNECTORS
        is_title = tok[:1].isupper() and (tok[1:].islower() or "-" in tok or "'" in tok)
        is_allcaps = tok.isupper() and len(tok) > 1

        if is_allcaps:
            flush_buf()
            continue

        if is_title or is_connector:
            buf.append(tok)
            if len(buf) > 4:
                # keep last 4 to stay bounded
                buf = buf[-4:]
        else:
            flush_buf()

    flush_buf()
    return out


def _classify_phrase(phrase: str) -> str:
    p = phrase.casefold()
    if "university" in p or "inc" in p or "corp" in p or "llc" in p:
        return "org"
    if "city" in p or "county" in p:
        return "place"
    # default conservative: concept
    return "concept"


def _taxonomy_seed(entity_type: str, tags: List[str]) -> List[str]:
    """
    Create a simple anchored taxonomy:
      - base bucket by entity_type
      - plus optional hierarchical tags like "sports/swimming/analytics" or "sports>swimming"
    """
    base_map = {
        "person": ["people"],
        "project": ["projects"],
        "org": ["orgs"],
        "place": ["places"],
        "concept": ["concepts"],
    }
    base = base_map.get(entity_type, ["entities"])
    extra: List[str] = []
    for t in tags:
        if not t:
            continue
        if "/" in t:
            parts = [p.strip() for p in t.split("/") if p.strip()]
            if len(parts) >= 2:
                extra = parts
                break
        if ">" in t:
            parts = [p.strip() for p in t.split(">") if p.strip()]
            if len(parts) >= 2:
                extra = parts
                break
    return base + extra


def _merge_entities(raw: List[RawEntity], heuristic_phrases: List[str]) -> List[EntityCard]:
    """
    Merge duplicates by normalized key.
    Resolve type collisions by precedence.
    Attach aliases + tags.
    """
    # key -> aggregate
    agg: Dict[str, Dict[str, Any]] = {}

    def upsert(name: str, entity_type: str, md: Dict[str, Any]) -> None:
        key = normalize_name(name)
        if not key:
            return
        if key not in agg:
            agg[key] = {
                "canonical": name.strip(),
                "entity_type": entity_type,
                "aliases": [name.strip()],
                "tags": [],
                "metadata": md,
            }
        else:
            # choose best entity_type by precedence
            cur_t = agg[key]["entity_type"]
            if _entity_type_precedence(entity_type) < _entity_type_precedence(cur_t):
                agg[key]["entity_type"] = entity_type
            agg[key]["aliases"].append(name.strip())

        # accumulate tags from md
        for t in _coerce_list(md.get("tags")):
            if t.strip():
                agg[key]["tags"].append(t.strip())

    for r in raw:
        upsert(r.name, r.entity_type, r.source_meta)

    # heuristic phrases: add only if not already present; treat as alias/canonical
    for ph in heuristic_phrases:
        key = normalize_name(ph)
        if not key:
            continue
        if key in agg:
            # treat as alias variant
            agg[key]["aliases"].append(ph.strip())
            continue
        agg[key] = {
            "canonical": ph.strip(),
            "entity_type": _classify_phrase(ph),
            "aliases": [ph.strip()],
            "tags": [],
            "metadata": {},
        }

    cards: List[EntityCard] = []
    for key, a in agg.items():
        canonical = a["canonical"]
        et = a["entity_type"]
        aliases = uniq_preserve_order(a["aliases"])
        tags = uniq_preserve_order(a["tags"])

        taxonomy = _taxonomy_seed(et, tags)
        eid = stable_entity_id(et, canonical)

        md = a.get("metadata") or {}
        meta_obj = EntityCardMetadata(
            source=md.get("source"),
            created_at=md.get("created_at"),
            doc_type=md.get("doc_type"),
            location=md.get("location") if isinstance(md.get("location"), str) else None,
            time_start=md.get("time_start"),
            time_end=md.get("time_end"),
            people=_coerce_list(md.get("people")),
            projects=_coerce_list(md.get("projects")),
            tags=_coerce_list(md.get("tags")),
        )

        # Avoid bloating metadata arrays for entity cards (keep minimal)
        meta_obj = EntityCardMetadata(
            source=meta_obj.source,
            created_at=meta_obj.created_at,
            doc_type=meta_obj.doc_type,
            location=meta_obj.location,
            time_start=meta_obj.time_start,
            time_end=meta_obj.time_end,
        )

        cards.append(
            EntityCard(
                entity_id=eid,
                entity_name=canonical,
                entity_type=et,
                aliases=aliases,
                taxonomy=taxonomy,
                tags=tags,
                metadata=meta_obj,
            )
        )

    return cards


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Entity Cards from ingested chunks.jsonl (local, deterministic).")
    parser.add_argument("--chunks", default="data/ingested/chunks.jsonl", help="Path to ingested chunks.jsonl")
    parser.add_argument("--out", default="data/ingested/entity_cards.jsonl", help="Output entity_cards.jsonl path")
    parser.add_argument(
        "--heuristics",
        action="store_true",
        help="Enable conservative titlecase phrase heuristics (still de-noised by frequency threshold).",
    )
    parser.add_argument(
        "--min_phrase_freq",
        type=int,
        default=2,
        help="Minimum corpus frequency for heuristic phrases to be kept.",
    )

    args = parser.parse_args()

    chunks_path = Path(args.chunks)
    out_path = Path(args.out)
    if not chunks_path.exists():
        raise SystemExit(f"Missing chunks file: {chunks_path}")

    raw_entities: List[RawEntity] = []
    phrase_counts: Counter[str] = Counter()

    for row in _iter_jsonl(chunks_path):
        md = row.get("metadata") or {}
        raw_entities.extend(_extract_from_metadata(md))

        if args.heuristics:
            txt = row.get("text") or ""
            for ph in _tokenize_titlecase_phrases(txt):
                phrase_counts[normalize_name(ph)] += 1

    heuristic_phrases: List[str] = []
    if args.heuristics:
        # deterministically choose representative phrase form (first seen) for each normalized key
        first_form: Dict[str, str] = {}
        for row in _iter_jsonl(chunks_path):
            txt = row.get("text") or ""
            for ph in _tokenize_titlecase_phrases(txt):
                k = normalize_name(ph)
                if k and k not in first_form:
                    first_form[k] = ph.strip()

        # keep phrases meeting frequency threshold
        kept_keys = [k for k, c in phrase_counts.items() if c >= int(args.min_phrase_freq)]
        kept_keys.sort()
        heuristic_phrases = [first_form[k] for k in kept_keys if k in first_form]

    cards = _merge_entities(raw_entities, heuristic_phrases)
    _emit_sorted_cards(cards, out_path)

    print(f"Wrote {len(cards)} entity cards → {out_path}")


if __name__ == "__main__":
    # Ensure backend/ and shared/ are importable when running as a script.
    # (Works when executed from repo root.)
    if os.getcwd() not in os.sys.path:
        os.sys.path.insert(0, os.getcwd())
    main()

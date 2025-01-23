from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import unquote, urlparse

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def source_txt_to_node_path(source_txt: str, nodes_dir: Path) -> Path:
    """
    Example:
      source_txt = data/harvested/txt/wikipedia_economics.txt
      node_path  = data/harvested/nodes/wikipedia_economics.node.json
    """
    stem = Path(source_txt).stem  # wikipedia_economics
    return nodes_dir / f"{stem}.node.json"


def load_node(node_path: Path) -> Dict[str, Any]:
    return json.loads(node_path.read_text(encoding="utf-8"))


def is_wikipedia_internal(url: str) -> bool:
    try:
        p = urlparse(url)
    except Exception:
        return False
    return (p.netloc.endswith("wikipedia.org") and p.path.startswith("/wiki/"))


def url_to_title(url: str) -> str:
    # https://en.wikipedia.org/wiki/Some_Page -> Some Page
    p = urlparse(url)
    if not p.path.startswith("/wiki/"):
        return ""
    slug = p.path.split("/wiki/", 1)[1]
    slug = unquote(slug)
    return slug.replace("_", " ")


def score_edge(query_tokens: List[str], edge: Dict[str, Any]) -> float:
    """
    Small lexical scorer: overlap between query and edge label/title/url title.
    """
    label = str(edge.get("label", "") or "")
    url = str(edge.get("url", "") or "")
    title = url_to_title(url)

    toks = set(tokenize(label) + tokenize(title))
    if not toks:
        return 0.0
    hits = sum(1 for t in query_tokens if t in toks)
    return float(hits)


def recommend_next_pages(
    query: str,
    citations: List[Dict[str, Any]],
    nodes_dir: str | Path = "data/harvested/nodes",
    top_n: int = 8,
    include_external: bool = False,
) -> List[Dict[str, Any]]:
    """
    citations: list of {source, section, chunk_id, score, quote}
    Uses RAG score per source-doc to weight which node edges matter most.
    """
    nodes_dir = Path(nodes_dir)
    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    # 1) Gather doc weights from citations (higher BM25 score => higher weight)
    doc_weight: Dict[str, float] = {}
    for c in citations:
        src = str(c.get("source", "") or "")
        s = float(c.get("score", 0.0) or 0.0)
        if not src:
            continue
        doc_weight[src] = max(doc_weight.get(src, 0.0), s)

    # 2) Load nodes for cited sources and accumulate candidate edges
    candidates: Dict[str, Dict[str, Any]] = {}  # key=url
    for src, w in doc_weight.items():
        node_path = source_txt_to_node_path(src, nodes_dir)
        if not node_path.exists():
            continue

        node = load_node(node_path)
        edges = node.get("edges", []) or []
        for e in edges:
            url = str(e.get("url", "") or "")
            kind = str(e.get("kind", "") or "")
            if not url:
                continue

            internal = is_wikipedia_internal(url)
            if not internal and not include_external:
                continue

            # lexical relevance (query vs edge label/title)
            rel = score_edge(q_tokens, e)
            if rel <= 0:
                continue

            # combine: doc weight * lexical relevance (+ small link frequency bonus)
            base = w * rel

            if url not in candidates:
                candidates[url] = {
                    "url": url,
                    "title": url_to_title(url) if internal else "",
                    "kind": kind,
                    "label": e.get("label", ""),
                    "score": 0.0,
                    "evidence": [],
                }

            candidates[url]["score"] += base
            candidates[url]["evidence"].append(
                {"from_source": src, "from_doc_score": w, "edge_label": e.get("label", ""), "rel": rel}
            )

    # 3) Rank and return
    ranked = sorted(candidates.values(), key=lambda x: float(x.get("score", 0.0)), reverse=True)[:top_n]

    # Add a short “why”
    out: List[Dict[str, Any]] = []
    for r in ranked:
        ev = r.get("evidence", [])[:2]
        out.append(
            {
                "title": r.get("title") or r.get("label") or r.get("url"),
                "url": r.get("url"),
                "kind": r.get("kind"),
                "score": round(float(r.get("score", 0.0)), 6),
                "why": "linked from high-scoring retrieved pages; label/title overlaps your query terms",
                "evidence": ev,
            }
        )
    return out

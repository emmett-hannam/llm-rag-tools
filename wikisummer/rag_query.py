from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from llm_summarize import summarize_with_ollama
from llm_summarize import summarize_with_ollama_stream
from recommend_next import recommend_next_pages


PROJECT_ROOT = Path(__file__).resolve().parent

TOKEN_RE = re.compile(r"[a-z0-9]+")

def print_eval(results: List[Tuple[float, Dict[str, Any]]], max_rows: int = 10) -> None:
    if not results:
        print("(eval) no results")
        return

    print("\n(eval) Top results:")
    print("-" * 100)
    print(f"{'rank':>4}  {'score':>10}  {'title':<28}  {'section':<22}  {'source':<28}  {'chunk_id'}")
    print("-" * 100)

    for i, (s, row) in enumerate(results[:max_rows], start=1):
        md = row.get("metadata", {}) or {}
        title = str(md.get("title", ""))[:28]
        section = str(md.get("section", ""))[:22]
        source = str(md.get("source", ""))[:28]
        chunk_id = str(row.get("chunk_id", ""))

        print(f"{i:>4}  {s:>10.6f}  {title:<28}  {section:<22}  {source:<28}  {chunk_id}")

    print("-" * 100)

def diversify_by_source(results, max_per_source=3):
    kept = []
    counts = Counter()
    for s, row in results:
        src = str((row.get("metadata") or {}).get("source", ""))
        if counts[src] >= max_per_source:
            continue
        counts[src] += 1
        kept.append((s, row))
    return kept

def build_bm25_index(chunks: List[Dict[str, Any]]):
    """
    Precompute doc frequencies and per-chunk token counts for BM25.
    """
    token_counts = []
    doc_freq = Counter()
    doc_lens = []
    for row in chunks:
        toks = tokenize(row.get("text",""))
        c = Counter(toks)
        token_counts.append(c)
        doc_lens.append(sum(c.values()))
        for t in c.keys():
            doc_freq[t] += 1
    avgdl = (sum(doc_lens) / max(1, len(doc_lens)))
    return token_counts, doc_freq, doc_lens, avgdl

def bm25_score(q_tokens: List[str], c_counts: Counter, doc_freq: Counter, doc_len: int, avgdl: float, N: int,
               k1: float = 1.2, b: float = 0.75) -> float:
    score = 0.0
    for t in q_tokens:
        df = doc_freq.get(t, 0)
        if df == 0:
            continue
        # IDF with +1 smoothing
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        tf = c_counts.get(t, 0)
        denom = tf + k1 * (1 - b + b * (doc_len / max(1e-9, avgdl)))
        score += idf * (tf * (k1 + 1)) / max(1e-9, denom)
    return score

def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def load_chunks_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def retrieve(query: str, chunks: List[Dict[str, Any]], top_k: int, require_strong: bool = True) -> List[Tuple[float, Dict[str, Any]]]:
    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    token_counts, doc_freq, doc_lens, avgdl = build_bm25_index(chunks)
    N = len(chunks)

    # pick "strong" query terms: longer than 5 chars and not super common in corpus
    strong_terms = [t for t in set(q_tokens) if len(t) >= 6 and doc_freq.get(t, 0) <= max(3, N // 50)]
    # if none, fall back to any >=6 char terms
    if not strong_terms:
        strong_terms = [t for t in set(q_tokens) if len(t) >= 6]

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for i, row in enumerate(chunks):
        text = row.get("text", "")
        c_counts = token_counts[i]
        doc_len = doc_lens[i]

        # --- MUST-MATCH GATE ---
        if require_strong and strong_terms:
            if not any(t in c_counts for t in strong_terms):
                continue

        s = bm25_score(q_tokens, c_counts, doc_freq, doc_len, avgdl, N)
        if s <= 0:
            continue

        # --- METADATA BOOSTS ---
        md = row.get("metadata", {}) or {}
        title = str(md.get("title", "")).lower()
        source = str(md.get("source", "")).lower()
        section = str(md.get("section", "")).lower()

        # boost if query terms appear in title / source / section
        boost = 1.0
        if any(t in title for t in set(q_tokens)):
            boost *= 1.35
        if any(t in source for t in set(q_tokens)):
            boost *= 1.20
        if any(t in section for t in set(q_tokens)):
            boost *= 1.10

        s *= boost
        scored.append((s, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]



def citation_min(row: Dict[str, Any], score_val: float, quote_chars: int) -> Dict[str, Any]:
    md = row.get("metadata", {}) or {}
    text = (row.get("text") or "").strip().replace("\n", " ")
    quote = text[:quote_chars] + ("…" if len(text) > quote_chars else "")
    return {
        "source": md.get("source", ""),
        "section": md.get("section", ""),
        "chunk_id": row.get("chunk_id", ""),
        "score": round(float(score_val), 6),
        "quote": quote,
    }

SPLIT_RE = re.compile(r"\s*(?:,| vs\.? | versus | and | & )\s*", re.IGNORECASE)

def split_query(q: str) -> List[str]:
    parts = [p.strip() for p in SPLIT_RE.split(q) if p.strip()]
    return parts if len(parts) >= 2 else [q]

def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal local RAG query over data/ingested/chunks.jsonl")
    ap.add_argument("query", nargs="+", help="Query text")
    ap.add_argument("--chunks", default="data/ingested/chunks.jsonl", help="Path to chunks.jsonl")
    ap.add_argument("--top-k", type=int, default=5, help="How many chunks to retrieve")
    ap.add_argument("--quote-chars", type=int, default=160, help="Chars of quote to include in citations")

    ap.add_argument(
        "--source-contains",
        default="",
        help="If set, only consider chunks whose metadata.source contains this substring (case-insensitive).",
    )

    ap.add_argument("--multi", action="store_true", help="Multi-topic mode (disables strict must-match gating).")
    ap.add_argument("--subqueries", action="store_true", help="Split query on 'vs', 'and', ',' and retrieve per-part, then merge.")
    ap.add_argument("--per-k", type=int, default=4, help="Top-k per subquery (used with --subqueries).")

    ap.add_argument(
        "--eval",
        action="store_true",
        help="Print a tiny evaluation table (score/title/section/source/chunk_id) for the top results.",
    )

    ap.add_argument("--recommend", action="store_true", help="Suggest next Wikipedia pages to harvest based on node edges + RAG scores.")
    ap.add_argument("--max-recs", type=int, default=8, help="How many recommendations to show.")
    ap.add_argument("--include-external", action="store_true", help="Include external/reference links as candidates (default: internal Wikipedia only).")

    ap.add_argument("--llm", choices=["none", "ollama"], default="none", help="Use an LLM to produce a final summary.")
    ap.add_argument("--model", default="llama3.1:latest", help="Ollama model name (if --llm ollama).")
    ap.add_argument("--stream", action="store_true", help="Stream LLM output as it generates (Ollama).")

    args = ap.parse_args()

    query = " ".join(args.query).strip()
    chunks_path = (PROJECT_ROOT / args.chunks).resolve()

    if not chunks_path.exists():
        print(f"Missing chunks file: {chunks_path}")
        print("Run: python ingest_txt_dir.py")
        return 2

    chunks = load_chunks_jsonl(chunks_path)

    # Optional corpus filter
    if args.source_contains:
        needle = args.source_contains.lower()
        before = len(chunks)
        chunks = [
            r for r in chunks
            if needle in str((r.get("metadata") or {}).get("source", "")).lower()
        ]
        print(f"Filter --source-contains='{args.source_contains}': {before} -> {len(chunks)} chunks")

    if not chunks:
        print("No chunks available after filtering.")
        return 0

    # --- Retrieval strategy (this MUST happen before printing/summarizing) ---
    if args.subqueries:
        parts = split_query(query)
        merged: Dict[str, Tuple[float, Dict[str, Any]]] = {}  # chunk_id -> (score, row)

        for part in parts:
            part_results = retrieve(part, chunks, top_k=args.per_k, require_strong=False)
            for s, row in part_results:
                cid = row.get("chunk_id", "")
                if not cid:
                    continue
                if cid not in merged or s > merged[cid][0]:
                    merged[cid] = (s, row)

        results = sorted(merged.values(), key=lambda x: x[0], reverse=True)
    else:
        results = retrieve(query, chunks, top_k=max(args.top_k, 10), require_strong=not args.multi)

    # Diversify + trim
    results = diversify_by_source(results, max_per_source=3)
    results = results[: args.top_k]

    if not results:
        print("No matches found.")
        return 0

    # Eval table
    if args.eval:
        print_eval(results, max_rows=max(10, args.top_k))

    # Minimal citations (also used for recommendations)
    citations = [citation_min(row, s, args.quote_chars) for (s, row) in results]

    print(f"Query: {query}\n")
    print("Minimal citations:")
    print(json.dumps(citations, ensure_ascii=False, indent=2))

    # Recommendations
    if args.recommend:
        recs = recommend_next_pages(
            query=query,
            citations=citations,
            nodes_dir=PROJECT_ROOT / "data/harvested/nodes",
            top_n=args.max_recs,
            include_external=args.include_external,
        )

        print("\nRecommended next pages to harvest:\n")
        if not recs:
            print("(none) — no strong link candidates found from current nodes.")
        else:
            print(json.dumps(recs, ensure_ascii=False, indent=2))

    # Context pack (debug)
    if args.eval:
        print("\nContext pack (for later LLM):\n")
        for i, (s, row) in enumerate(results, start=1):
            md = row.get("metadata", {}) or {}
            src = md.get("source", "")
            sec = md.get("section", "")
            cid = row.get("chunk_id", "")
            print(f"[{i}] {src} — {sec} — {cid} (score={round(float(s), 6)})")
            print(row.get("text", "").strip())
            print()

    # Build small LLM contexts (keep prompt small for speed)
    MAX_CONTEXT_CHARS = 600
    LLM_TOP_N = 2
    contexts: List[Dict[str, Any]] = []
    for s, row in results[:LLM_TOP_N]:
        md = row.get("metadata", {}) or {}
        contexts.append(
            {
                "text": (row.get("text") or "").strip()[:MAX_CONTEXT_CHARS],
                "source": md.get("source", ""),
                "section": md.get("section", ""),
                "chunk_id": row.get("chunk_id", ""),
            }
        )

    # LLM summarize (optional)
    if args.llm == "ollama":
        if args.stream:
            print("\nLLM Summary (streaming):\n")
            for chunk in summarize_with_ollama_stream(query=query, contexts=contexts, model=args.model):
                print(chunk, end="", flush=True)
            print()
        else:
            print("\nLLM Summary:\n")
            answer = summarize_with_ollama(query=query, contexts=contexts, model=args.model)
            print(answer)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

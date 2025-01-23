from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup, Tag

API_URL = "https://en.wikipedia.org/w/api.php"
BASE_WIKI = "https://en.wikipedia.org"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36"
}

CITATION_RE = re.compile(r"\[\s*\d+\s*\]")  # [1], [ 23 ], etc.

DROP_SECTIONS_DEFAULT = {
    "references",
    "notes",
    "further reading",
    "bibliography",
    "external links",
    "see also",
}


def slugify_title(title: str) -> str:
    """
    Turn a page title into a safe-ish filename slug.
    Spaces -> underscores, remove weird chars, collapse repeats.
    """
    s = title.strip().lower().replace(" ", "_")
    s = re.sub(r"[^a-z0-9_()-]+", "", s)     # keep a-z0-9_()- only
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "untitled"


def clean_text(s: str) -> str:
    s = s.replace("\xa0", " ")
    s = CITATION_RE.sub("", s)          # remove numeric citations
    s = s.replace("[edit]", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fetch_wikipedia_parsed(page_title: str) -> Dict[str, Any]:
    """
    Use MediaWiki API to fetch parsed HTML for a single page.
    If the page doesn't exist, the API returns an error or missing indicator.
    """
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text|sections",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
    }
    resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return resp.json()


def normalize_href(href: str) -> Tuple[str, str]:
    """
    Returns: (kind, normalized_url)
      kind in {"internal", "external", "other"}
    """
    if not href:
        return ("other", "")

    if href.startswith("#"):
        return ("other", "")

    if href.startswith("//"):
        href = "https:" + href

    if href.startswith("http://") or href.startswith("https://"):
        return ("external", href)

    if href.startswith("/wiki/") or href.startswith("/w/"):
        return ("internal", urljoin(BASE_WIKI, href))

    parsed = urlparse(href)
    if parsed.scheme:
        return ("other", href)

    return ("other", urljoin(BASE_WIKI, href))


def strip_links_and_collect_edges(root: Tag) -> List[Dict[str, str]]:
    """
    Collect hrefs as edges, then replace <a> tags with their visible text
    so the exported TXT has no embedded links.
    """
    edges_by_url: Dict[str, Dict[str, str]] = {}

    for a in root.find_all("a", href=True):
        href = a.get("href", "")
        kind, url = normalize_href(href)

        # Remove hyperlink markup regardless; keep its text content
        label = clean_text(a.get_text(" ", strip=True)) or ""
        a.unwrap()

        if not url:
            continue

        key = url
        if key not in edges_by_url:
            edges_by_url[key] = {"kind": kind, "url": url, "label": label}
        else:
            # keep first non-empty label
            if not edges_by_url[key].get("label") and label:
                edges_by_url[key]["label"] = label

    return [edges_by_url[k] for k in sorted(edges_by_url.keys())]


def extract_sections_text(root: Tag) -> Dict[str, List[str]]:
    """
    Convert content into section_title -> list of blocks (paragraphs / lists).
    Assumes links are already stripped from DOM.
    """
    sections: Dict[str, List[str]] = {"Introduction": []}
    current = "Introduction"

    for el in root.find_all(["h2", "h3", "p", "ul", "ol"], recursive=True):
        if not isinstance(el, Tag):
            continue

        name = el.name.lower()

        if name in {"h2", "h3"}:
            heading = clean_text(el.get_text(" ", strip=True))
            if heading:
                current = heading
                sections.setdefault(current, [])
            continue

        if name == "p":
            txt = clean_text(el.get_text(" ", strip=True))
            if txt:
                sections[current].append(txt)
            continue

        if name in {"ul", "ol"}:
            items = []
            for li in el.find_all("li", recursive=False):
                li_txt = clean_text(li.get_text(" ", strip=True))
                if li_txt:
                    items.append(f"- {li_txt}")
            if items:
                sections[current].append("\n".join(items))
            continue

    return {k: v for k, v in sections.items() if any(b.strip() for b in v)}


def filter_drop_sections(
    sections: Dict[str, List[str]],
    drop_sections: set[str],
) -> Dict[str, List[str]]:
    """
    Drop sections by case-insensitive exact match.
    """
    if not drop_sections:
        return sections

    drop_norm = {s.strip().lower() for s in drop_sections}
    return {k: v for k, v in sections.items() if k.strip().lower() not in drop_norm}


def write_txt(path: Path, title: str, source_url: str, sections: Dict[str, List[str]]) -> Dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = []
    lines.append(title)
    lines.append("=" * len(title))
    lines.append("")
    lines.append(f"Source: {source_url}")
    lines.append(f"Harvested: {ts}")
    lines.append("")
    lines.append("")

    blocks = 0
    for sec, sec_blocks in sections.items():
        lines.append(f"## {sec}")
        lines.append("")
        for b in sec_blocks:
            lines.append(b)
            lines.append("")
            blocks += 1
        lines.append("")

    text = "\n".join(lines).strip() + "\n"
    path.write_text(text, encoding="utf-8")
    return {"sections": len(sections), "blocks": blocks, "bytes": path.stat().st_size, "chars": len(text)}


def write_json(path: Path, obj: Dict[str, Any]) -> Dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    path.write_text(s, encoding="utf-8")
    return {"bytes": path.stat().st_size, "chars": len(s)}


def is_page_missing(api_data: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Detect "page not found" from MediaWiki API response.
    Returns (missing?, message)
    """
    if "error" in api_data:
        # common: {"error":{"code":"missingtitle","info":"The page you specified doesn't exist"}}
        info = api_data.get("error", {}).get("info", "Unknown error")
        return True, info

    parse = api_data.get("parse")
    if not isinstance(parse, dict):
        return True, "Unexpected API response shape (missing parse)."

    # parse exists but no text
    if "text" not in parse:
        return True, "Unexpected API response shape (missing parse.text)."

    return False, ""


def build_paths(base_dir: Path, slug: str) -> Tuple[Path, Path, Path]:
    txt_dir = base_dir / "txt"
    node_dir = base_dir / "nodes"
    debug_dir = base_dir / "debug"
    out_txt = txt_dir / f"wikipedia_{slug}.txt"
    out_node = node_dir / f"wikipedia_{slug}.node.json"
    out_debug = debug_dir / f"wikipedia_{slug}_debug.json"
    return out_txt, out_node, out_debug


def main() -> int:
    parser = argparse.ArgumentParser(description="Harvest a single Wikipedia page into clean TXT + node edges JSON.")
    parser.add_argument(
        "title",
        nargs="+",
        help='Wikipedia page title, e.g. Economics OR "Behavioral economics"',
    )
    parser.add_argument(
        "--out-base",
        default="data/harvested",
        help="Base output directory. Subdirs txt/, nodes/, debug/ will be created within it.",
    )
    parser.add_argument(
        "--keep-references",
        action="store_true",
        help="Keep References/External links/etc sections in TXT (default: drop).",
    )
    args = parser.parse_args()

    page_title = " ".join(args.title).strip()
    slug = slugify_title(page_title)

    base_dir = Path(args.out_base)
    out_txt, out_node, out_debug = build_paths(base_dir, slug)

    print(f"Title: {page_title}")
    print(f"Slug:  {slug}")
    print(f"Fetching via MediaWiki API...")

    try:
        data = fetch_wikipedia_parsed(page_title)
    except requests.RequestException as e:
        print(f"Request failed: {e}", file=sys.stderr)
        return 2

    # Always write debug snapshot of raw API response (capped)
    out_debug.parent.mkdir(parents=True, exist_ok=True)
    out_debug.write_text(json.dumps(data, indent=2)[:200_000], encoding="utf-8")

    missing, msg = is_page_missing(data)
    if missing:
        print("page not found")
        # keep the message short but helpful
        if msg:
            print(f"Details: {msg}")
        print(f"Debug saved: {out_debug.resolve()}")
        return 1

    html = data["parse"]["text"]
    # Prefer canonical title if present (redirect targets etc.)
    canonical_title = data["parse"].get("title") or page_title
    canonical_url = f"{BASE_WIKI}/wiki/{canonical_title.replace(' ', '_')}"

    soup = BeautifulSoup(html, "html.parser")
    root = soup.find(class_="mw-parser-output") or soup

    edges = strip_links_and_collect_edges(root)
    sections = extract_sections_text(root)

    if not args.keep_references:
        sections = filter_drop_sections(sections, DROP_SECTIONS_DEFAULT)

    txt_stats = write_txt(out_txt, canonical_title, canonical_url, sections)

    node = {
        "node_id": canonical_url,
        "title": canonical_title,
        "source": "wikipedia",
        "harvested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "edges": edges,
        "meta": {
            "edge_count": len(edges),
            "section_count": len(sections),
            "text_blocks": sum(len(v) for v in sections.values()),
            "input_title": page_title,
            "slug": slug,
        },
    }
    node_stats = write_json(out_node, node)

    print("\nDone ✅")
    print(f"TXT:   {out_txt.resolve()}  ({txt_stats['bytes']} bytes)")
    print(f"NODE:  {out_node.resolve()} ({node_stats['bytes']} bytes)")
    print(f"DEBUG: {out_debug.resolve()}")
    print(f"Edges: {len(edges)} | Sections: {txt_stats['sections']} | Blocks: {txt_stats['blocks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

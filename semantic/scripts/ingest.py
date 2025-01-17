# PATH: scripts/ingest.py
from __future__ import annotations

import sys
from pathlib import Path

# --- Repo-root bootstrap (prevents import issues when running scripts directly) ---
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
# -------------------------------------------------------------------------------

from scripts.ingestion import IngestConfig, iter_supported_files, make_chunks_for_file


def _get_cfg_docs_dir(cfg: IngestConfig) -> Path:
    """
    Backward/forward compatible:
    - docs_dir (preferred)
    - docs_path / docs_root / input_dir (common variants)
    - fallback: data/docs
    """
    for attr in ("docs_dir", "docs_path", "docs_root", "input_dir", "docs"):
        v = getattr(cfg, attr, None)
        if v:
            return Path(v)
    return Path("data/docs")


def _get_cfg_out_path(cfg: IngestConfig) -> Path:
    """
    Backward/forward compatible:
    - out_path (preferred)
    - output_path / chunks_path (common variants)
    - fallback: data/ingested/chunks.jsonl
    """
    for attr in ("out_path", "output_path", "chunks_path", "out"):
        v = getattr(cfg, attr, None)
        if v:
            return Path(v)
    return Path("data/ingested/chunks.jsonl")


def main() -> None:
    cfg = IngestConfig()

    docs_dir = _get_cfg_docs_dir(cfg)
    out_path = _get_cfg_out_path(cfg)

    rows = []
    for p in iter_supported_files(docs_dir):
        rows.extend(make_chunks_for_file(p, cfg))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(r.model_dump_json() + "\n")

    print(f"Wrote {len(rows)} chunks → {out_path}")


if __name__ == "__main__":
    main()

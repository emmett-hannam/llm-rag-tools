# LLM / RAG Tools

Three local-first **retrieval-augmented generation (RAG)** projects I built in January 2025 while
exploring how to do document Q&A and summarization fully offline — using a local
[Chroma](https://www.trychroma.com/) vector store and a self-hosted [Ollama](https://ollama.com/) LLM,
with **no external API keys**.

> 🗓️ Built January 2025 · 🐍 Python (FastAPI/Flask backends + vanilla-JS frontends) · 🔒 Local-first, no cloud APIs
>
> 📦 *Archival import (2026). Commit dates backdated to the original work. Each project keeps its own
> `README.md`. Virtual environments, `__pycache__`, and the local `data/` stores (Chroma DBs + any ingested
> personal documents) are excluded — see each project's README to re-ingest your own documents.*

Each project is self-contained in its own folder with its own `requirements.txt` and `README.md`.

## Projects

### `semantic/` — knowledge base with entity anchoring *(the most complete)*
A structured, local-first RAG service with deterministic ingestion, a persistent Chroma store, and
**entity-card extraction** (pulling out and anchoring named entities/taxonomy so retrieval is grounded
rather than purely fuzzy). FastAPI backend, vanilla-JS frontend, pytest test suite, YAML config.
*33 Python modules across `backend/`, `shared/`, `scripts/`.*

### `resume/` — offline document Q&A
A compact local RAG app: ingest documents into Chroma, embed with sentence-transformers, and answer
questions against them using a local Ollama model — fully offline. FastAPI backend + simple JS frontend.

### `wikisummer/` — Wikipedia harvest → summarize pipeline
An end-to-end pipeline that harvests Wikipedia articles, chunks and indexes them in Chroma, then supports
RAG querying with optional Ollama summarization and a recommendation step. CLI scripts
(`harvest_wikipedia_to_txt_and_node.py`, `llm_summarize.py`, `rag_query.py`) plus a Flask backend.

## Common shape

```
<project>/
├── backend/        # API + RAG pipeline (ingest, embed, retrieve, generate)
├── frontend/       # lightweight JS UI
├── shared/         # shared config / utilities
├── requirements.txt
└── README.md       # project-specific setup & run instructions
```

## Running

Each project documents its own steps, but the pattern is:

```bash
cd semantic                       # or resume / wikisummer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# (install + pull a model in Ollama for generation)
# then run the backend and open the frontend — see the project README
```

## Why local-first?

These were a deliberate exercise in building useful LLM tooling **without** sending data to a third-party
API — everything (embeddings, vector store, generation) runs on your own machine.

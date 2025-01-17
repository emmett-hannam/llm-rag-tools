# Local Knowledge Base (Local-first RAG)

This project runs fully locally (macOS-friendly) using:
- FastAPI backend
- Deterministic ingestion + chunking
- Persistent Chroma vector store
- sentence-transformers embeddings
- Optional Ollama grounded generation

Python: **3.11**  
Dependency invariant: **numpy >= 1.26 and < 2.1**

---

## Quickstart

### 1) Create + activate venv (macOS)

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

2) Run backend

source .venv311/bin/activate
uvicorn backend.main:app --reload --port 8000

Health check:

curl http://127.0.0.1:8000/health

Step 6 — Entity Cards + Taxonomy Anchoring

Step 6 adds:

    Deterministic Entity Card generation from corpus metadata (+ optional conservative heuristics)

    Stable entity IDs (UUIDv5) across re-runs

    Entity Cards indexed in a separate Chroma collection: entity_cards

    New endpoint: POST /api/entities/search

    Optional (flagged) entity-aware query expansion in /api/ask

Commands
A) Ingest docs (Step 2)

source .venv311/bin/activate
python scripts/ingest.py

B) Index chunks (Step 4)

source .venv311/bin/activate
python scripts/index_chroma.py

C) Extract Entity Cards (Step 6)

source .venv311/bin/activate
python scripts/extract_entities.py

Optional conservative heuristics (still de-noised by frequency threshold):

source .venv311/bin/activate
python scripts/extract_entities.py --heuristics --min_phrase_freq 2

Output:

    data/ingested/entity_cards.jsonl

D) Index Entity Cards (Step 6)

source .venv311/bin/activate
python scripts/index_entity_cards.py

This indexes into:

    Chroma dir: data/chroma/

    Collection: entity_cards

API Examples
Entity search

curl -X POST http://127.0.0.1:8000/api/entities/search \
  -H "Content-Type: application/json" \
  -d '{"query":"swim analytics", "top_k": 8}'

Ask (existing contract)

curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is Swim Analytics?"}'

Ask with entity expansion enabled (SAFE + bounded)

ENTITY_EXPANSION_ENABLED=1 \
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What is Swim Analytics?"}'

Running tests

source .venv311/bin/activate
pytest -q

Ollama (optional)

Ollama is optional and must NOT be required for tests.

Enable grounded generation:

export OLLAMA_ENABLED=1
export OLLAMA_URL=http://localhost:11434
export OLLAMA_MODEL=llama3
uvicorn backend.main:app --reload --port 8000


---

```text
PATH: scripts/__init__.py

# Intentionally empty: allows importing scripts.* in tests for deterministic execution.

PATH: shared/__init__.py

# Shared datatypes / contracts live here.

PATH: backend/__init__.py

# Backend package marker.

PATH: macOS COMMANDS (exact)

# Activate venv
source .venv311/bin/activate

# Ingest docs → chunks.jsonl
python scripts/ingest.py

# Extract entity cards → entity_cards.jsonl
python scripts/extract_entities.py

# Index chunks (existing)
python scripts/index_chroma.py

# Index entity cards (new)
python scripts/index_entity_cards.py

# Run backend
uvicorn backend.main:app --reload --port 8000

# Run tests
pytest -q

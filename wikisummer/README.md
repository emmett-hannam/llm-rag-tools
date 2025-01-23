## WikiSummer Pipeline (Harvest → Ingest → Summarize)

All commands below assume you are in the repo root (`wikisummer/`) and using Python 3.11 in `.venv311`.

### 0) Environment

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
pip install requests
pip install bs4
```

### 1) Harvest
```bash
python harvest_wikipedia_to_txt_and_node.py "Economics"
```

```bash
python harvest_wikipedia_to_txt_and_node.py "Economics" --keep-references
```

### 2) Ingest
```bash
python ./scripts/ingest_txt_dir.py
python ./scripts/ingest_txt_dir.py --chunk-size 1600 --overlap 200
```

### 3) Query + Summarize

#### 3.A) Retrieve Only
```bash
python rag_query.py "what is economics" --eval
python rag_query.py "what is economics" --source-contains economics --eval
```

#### 3.B) Summarize with Ollama
```bash
ollama run llama3.2:3b "ping"
python rag_query.py "what is economics" --llm ollama --stream --model "llama3.2:3b"
#Larger/slower
python rag_query.py "what is economics" --llm ollama --stream --model "llama3.1:latest"
```

#### 3.C) Recommender
```bash
python rag_query.py "what is economics" --llm ollama --stream --model "llama3.2:3b" --recommend
```
```bash
python rag_query.py "what is economics" --llm ollama --stream --model "llama3.2:3b" --recommend --include-external
```

## Front End run
```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt

make run
```
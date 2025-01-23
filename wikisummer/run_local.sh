#!/usr/bin/env bash
set -e

source .venv311/bin/activate

echo "Starting backend on http://127.0.0.1:8000"
uvicorn backend.api:app --reload &
sleep 1

echo "Serving frontend on http://127.0.0.1:8080"
cd frontend
python -m http.server 8080

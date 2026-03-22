#!/usr/bin/env bash
# run.sh — convenience script to start the API server
# Usage:
#   ./run.sh           → mock mode (no model download)
#   ./run.sh prod      → real HuggingFace model
#   ./run.sh test      → run the test suite

set -e

MODE=${1:-mock}

if [ "$MODE" = "test" ]; then
    echo "Running test suite..."
    USE_MOCK=true python -m pytest tests/ -v
elif [ "$MODE" = "prod" ]; then
    echo "Starting in PRODUCTION mode (real model)..."
    USE_MOCK=false uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
else
    echo "Starting in MOCK mode (no download needed)..."
    USE_MOCK=true uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
fi

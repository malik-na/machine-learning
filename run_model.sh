#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
WORD="${1:-hello}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: virtual environment not found at $ROOT_DIR/.venv"
  echo "Create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "[1/4] Downloading dataset"
"$PYTHON_BIN" -m src.lang_detect.download_dataset --strict-english

echo "[2/4] Building processed dataset"
"$PYTHON_BIN" -m src.lang_detect.data_prep

echo "[3/4] Training model"
"$PYTHON_BIN" -m src.lang_detect.train

echo "[4/4] Predicting word: $WORD"
"$PYTHON_BIN" -m src.lang_detect.predict \
  --word "$WORD" \
  --model "$ROOT_DIR/models/model.joblib" \
  --vectorizer "$ROOT_DIR/models/vectorizer.joblib"

echo "[done] Rendering result dashboard"
"$PYTHON_BIN" -m src.lang_detect.display_results --mode classic --word "$WORD"

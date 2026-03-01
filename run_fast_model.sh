#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
WORD="${1:-hello}"
WANDB_MODE="${WANDB_MODE:-offline}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: virtual environment not found at $ROOT_DIR/.venv"
  echo "Create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "[1/4] Building CSV dataset"
"$PYTHON_BIN" -m src.lang_detect.data_prep

echo "[2/4] Exporting fastText train/valid files"
"$PYTHON_BIN" -m src.lang_detect.export_fasttext_data

echo "[3/4] Training fastText (WANDB_MODE=$WANDB_MODE)"
"$PYTHON_BIN" -m src.lang_detect.train_fasttext --wandb-mode "$WANDB_MODE"

echo "[4/4] Predicting word: $WORD"
"$PYTHON_BIN" -m src.lang_detect.predict_fasttext --word "$WORD" --model "$ROOT_DIR/models/fasttext_model.bin"

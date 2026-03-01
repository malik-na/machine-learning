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

echo "[1/6] Downloading dataset (strict English)"
"$PYTHON_BIN" -m src.lang_detect.download_dataset --strict-english

echo "[2/6] Building processed dataset"
"$PYTHON_BIN" -m src.lang_detect.data_prep

echo "[3/6] Ensuring benchmark and running transformer training pipeline"
"$PYTHON_BIN" -m src.lang_detect.pipeline \
  --force-train \
  --enable-transformer \
  --transformer-backbone xlm-roberta-large \
  --transformer-epochs 6 \
  --transformer-max-len 24 \
  --use-ensemble \
  --export-onnx

echo "[4/6] Exporting ONNX artifacts from promoted checkpoint (if available)"
"$PYTHON_BIN" -m src.lang_detect.export_onnx || true

echo "[5/6] Predicting transformer output for word: $WORD"
"$PYTHON_BIN" -m src.lang_detect.predict_transformer --word "$WORD" --runtime auto

echo "[6/6] Predicting fastText fallback for comparison: $WORD"
"$PYTHON_BIN" -m src.lang_detect.predict_fasttext --word "$WORD" --model "$ROOT_DIR/models/fasttext_model.bin"

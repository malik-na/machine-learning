#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
WANDB_MODE="${WANDB_MODE:-offline}"
EPOCHS="${EPOCHS:-12}"
NOTIFY_ON_RUN="${NOTIFY_ON_RUN:-1}"
ENABLE_TRANSFORMER="${ENABLE_TRANSFORMER:-0}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: virtual environment not found at $ROOT_DIR/.venv"
  echo "Create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

mkdir -p "$ROOT_DIR/logs" "$ROOT_DIR/reports" "$ROOT_DIR/data/processed"

PIPELINE_ARGS=(--wandb-mode "$WANDB_MODE" --epochs "$EPOCHS")
if [[ "$ENABLE_TRANSFORMER" != "1" ]]; then
  PIPELINE_ARGS+=(--no-enable-transformer)
fi

"$PYTHON_BIN" -m src.lang_detect.pipeline "${PIPELINE_ARGS[@]}"
"$PYTHON_BIN" -m src.lang_detect.display_results --mode auto

if [[ "$NOTIFY_ON_RUN" == "1" ]]; then
  "$PYTHON_BIN" -m src.lang_detect.notify_training_result --title "rmod-auto training"
fi

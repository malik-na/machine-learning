# Word Language Classifier (English vs Non-English)

This project provides a minimal machine learning scaffold to classify whether a single word is likely English or not.

## Approach

- Character n-gram TF-IDF features
- Logistic Regression classifier
- Binary labels: `1` = English, `0` = Non-English

This baseline is lightweight and works well for short word-level classification tasks.

## Project layout

```text
data/
  raw/
    english_words.txt
    non_english_words.txt
  processed/
models/
src/
  lang_detect/
    config.py
    data_prep.py
    features.py
    train.py
    predict.py
tests/
```

## Quickstart

1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

For accuracy-first transformer training/inference, this installs:
- `torch`
- `transformers`
- `datasets`
- `accelerate`
- `onnxruntime`

3. Download a free large dataset (recommended)

```bash
python -m src.lang_detect.download_dataset
```

This uses `wordfreq` to generate large English and non-English word lists in `data/raw/`.
By default, strict English filtering is enabled: words found in any non-English list are removed from the English list.
To allow overlap words in English, use `python -m src.lang_detect.download_dataset --no-strict-english`.

4. Add your own datasets (optional override)

- Put one word per line in:
  - `data/raw/english_words.txt`
  - `data/raw/non_english_words.txt`

Sample starter files are already included.

5. Train

```bash
python -m src.lang_detect.train
```

6. Predict

```bash
python -m src.lang_detect.predict --word hello
```

## One-command run

Use the helper script to run dataset download, prep, training, and a sample prediction:

```bash
./run_model.sh
```

`run_model.sh` now predicts using the exact artifacts it just trained:
`models/model.joblib` and `models/vectorizer.joblib`.

Or use the short alias wrapper:

```bash
./rmod
./rmod bonjour
```

`rmod` now ends with a formatted text dashboard showing metrics and prediction details.

For fastText + visual tracking:

```bash
WANDB_MODE=offline ./rmodf
WANDB_MODE=online ./rmodf hello
```

`run_fast_model.sh` now predicts using the exact artifact it just trained:
`models/fasttext_model.bin`.

For highest-accuracy transformer stack:

```bash
./run_transformer_model.sh
./rmodt bonjour
```

## Automated scheduled pipeline

Run the full automated data + training + graph pipeline manually:

```bash
./rmod-auto
```

`rmod-auto` now ends with a formatted text dashboard from the latest pipeline run.
It includes validation and benchmark metrics, selected candidate ID/family, and promotion state.
The dashboard shows both `delta_best` (vs best prior model) and `delta_prev` (vs previous run).
Each scheduled run also sends a macOS notification with just the latest deltas.
The pipeline now augments data from live Wikimedia random-summary API calls each run.
Live words are buffered and training is skipped until enough new unique words accumulate.
The pipeline creates a fixed benchmark holdout (`data/processed/benchmark.csv`) and excludes it from training.

Install scheduling on macOS (`launchd`) with default 5-minute interval:

```bash
./scripts/install_scheduler.sh
```

Install hourly scheduler:

```bash
./scripts/install_hourly_scheduler.sh
```

Uninstall scheduler:

```bash
./scripts/uninstall_scheduler.sh
```

Automation outputs:

- Run history CSV: `data/processed/training_history.csv`
- Auto-updated metric graph: `reports/training_metrics.png`
- Scheduler logs: `logs/pipeline.log` and `logs/pipeline.err.log`

Improvement rule used by the pipeline:

- Candidate selection uses benchmark Macro F1 (accuracy tie-breaker).
- Promotion policy `benchmark_gate` promotes only when:
  - candidate benchmark Macro F1 improves by at least `0.002`
  - candidate benchmark accuracy does not drop more than `0.001`
- If promotion fails, active champion remains unchanged.

You can reprint dashboards without retraining:

```bash
python -m src.lang_detect.display_results --mode classic --word hello
python -m src.lang_detect.display_results --mode auto
```

To disable notifications for a manual run:

```bash
NOTIFY_ON_RUN=0 ./rmod-auto
```

To force training even when data is unchanged:

```bash
.venv/bin/python -m src.lang_detect.pipeline --force-train
```

Run with sklearn challenger and benchmark rebuild:

```bash
.venv/bin/python -m src.lang_detect.pipeline --enable-sklearn-challenger --rebuild-benchmark
```

Run with transformer + ONNX + ensemble path (accuracy-first):

```bash
.venv/bin/python -m src.lang_detect.pipeline \
  --enable-transformer \
  --transformer-backbone xlm-roberta-large \
  --transformer-epochs 6 \
  --transformer-max-len 24 \
  --use-ensemble \
  --hard-negative-path data/raw/hard_negatives_non_english.txt \
  --export-onnx
```

Change promotion policy:

```bash
.venv/bin/python -m src.lang_detect.pipeline --promotion-policy always_latest
```

To disable live data augmentation:

```bash
.venv/bin/python -m src.lang_detect.pipeline --no-live-augment
```

To disable transformer candidate path:

```bash
.venv/bin/python -m src.lang_detect.pipeline --no-enable-transformer
```

Quick sanity checks after a strict-English rebuild:

```bash
.venv/bin/python -m src.lang_detect.download_dataset --strict-english
.venv/bin/python -m src.lang_detect.data_prep
.venv/bin/python -m src.lang_detect.predict --word bonjour --model models/model.joblib --vectorizer models/vectorizer.joblib
.venv/bin/python -m src.lang_detect.predict --word hello --model models/model.joblib --vectorizer models/vectorizer.joblib
```

## Notes

- Better and more balanced datasets lead to better results.
- If words include scripts outside Latin characters, keep those examples in the non-English set for robust behavior.

## Fast training + visual progress

If you want faster iteration and live training metrics, use fastText with Weights & Biases.

1. Export fastText train/valid files

```bash
python -m src.lang_detect.export_fasttext_data
```

2. Train with visual logging (offline dashboard files by default)

```bash
python -m src.lang_detect.train_fasttext --wandb-mode offline
```

3. Predict with fastText model

```bash
python -m src.lang_detect.predict_fasttext --word hello
```

To stream metrics to your online W&B workspace, login once and run with `--wandb-mode online`.
Offline runs are written under the `wandb/` directory.

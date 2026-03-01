import csv
import datetime as dt
import importlib
import json
from pathlib import Path

from .config import BENCHMARK_MANIFEST_PATH, BENCHMARK_PATH, DATASET_PATH


DEFAULT_BENCHMARK_SEED = 20260228
DEFAULT_BENCHMARK_RATIO = 0.2


def _load_dataset_rows(dataset_path: Path) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = row["word"].strip().lower()
            if not word:
                continue
            rows.append((word, int(row["label"])))
    return rows


def _write_benchmark(path: Path, rows: list[tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "label"])
        writer.writerows(rows)


def _write_manifest(
    manifest_path: Path,
    benchmark_path: Path,
    seed: int,
    benchmark_ratio: float,
    benchmark_rows: int,
) -> None:
    payload = {
        "version": 1,
        "seed": seed,
        "benchmark_ratio": benchmark_ratio,
        "benchmark_rows": benchmark_rows,
        "benchmark_path": str(benchmark_path),
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_benchmark_rows(benchmark_path: Path = BENCHMARK_PATH) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    if not benchmark_path.exists():
        return rows

    with benchmark_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["word"].strip().lower(), int(row["label"])))
    return rows


def load_benchmark_words(benchmark_path: Path = BENCHMARK_PATH) -> set[str]:
    return {word for word, _ in load_benchmark_rows(benchmark_path)}


def ensure_benchmark(
    dataset_path: Path = DATASET_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    manifest_path: Path = BENCHMARK_MANIFEST_PATH,
    seed: int = DEFAULT_BENCHMARK_SEED,
    benchmark_ratio: float = DEFAULT_BENCHMARK_RATIO,
    rebuild: bool = False,
) -> dict[str, int | str | float]:
    if benchmark_path.exists() and manifest_path.exists() and not rebuild:
        rows = load_benchmark_rows(benchmark_path)
        return {
            "benchmark_path": str(benchmark_path),
            "benchmark_rows": len(rows),
            "seed": seed,
            "benchmark_ratio": benchmark_ratio,
            "reused": 1,
        }

    model_selection = importlib.import_module("sklearn.model_selection")

    dataset_rows = _load_dataset_rows(dataset_path)
    if not dataset_rows:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    words = [word for word, _ in dataset_rows]
    labels = [label for _, label in dataset_rows]

    _, benchmark_words, _, benchmark_labels = model_selection.train_test_split(
        words,
        labels,
        test_size=benchmark_ratio,
        random_state=seed,
        stratify=labels,
    )

    benchmark_rows = list(zip(benchmark_words, benchmark_labels))
    _write_benchmark(benchmark_path, benchmark_rows)
    _write_manifest(
        manifest_path=manifest_path,
        benchmark_path=benchmark_path,
        seed=seed,
        benchmark_ratio=benchmark_ratio,
        benchmark_rows=len(benchmark_rows),
    )

    return {
        "benchmark_path": str(benchmark_path),
        "benchmark_rows": len(benchmark_rows),
        "seed": seed,
        "benchmark_ratio": benchmark_ratio,
        "reused": 0,
    }


def evaluate_fasttext_model(
    model_path: Path,
    benchmark_path: Path = BENCHMARK_PATH,
) -> dict[str, float]:
    metrics = importlib.import_module("sklearn.metrics")
    fasttext = importlib.import_module("fasttext")

    rows = load_benchmark_rows(benchmark_path)
    if not rows:
        raise ValueError(f"Benchmark is empty: {benchmark_path}")

    model = fasttext.load_model(str(model_path))
    true_labels = ["__label__en" if label == 1 else "__label__non_en" for _, label in rows]
    pred_labels: list[str] = []
    for word, _ in rows:
        pred = model.f.predict(word, 1, 0.0, "strict")
        pred_labels.append(pred[0][1])

    acc = metrics.accuracy_score(true_labels, pred_labels)
    macro_f1 = metrics.f1_score(true_labels, pred_labels, average="macro")
    cm = metrics.confusion_matrix(true_labels, pred_labels, labels=["__label__non_en", "__label__en"])

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }


def evaluate_sklearn_model(
    model_path: Path,
    vectorizer_path: Path,
    benchmark_path: Path = BENCHMARK_PATH,
) -> dict[str, float]:
    metrics = importlib.import_module("sklearn.metrics")
    joblib = importlib.import_module("joblib")

    rows = load_benchmark_rows(benchmark_path)
    if not rows:
        raise ValueError(f"Benchmark is empty: {benchmark_path}")

    words = [word for word, _ in rows]
    labels = [label for _, label in rows]

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    X = vectorizer.transform(words)
    preds = model.predict(X)
    acc = metrics.accuracy_score(labels, preds)
    macro_f1 = metrics.f1_score(labels, preds, average="macro")
    cm = metrics.confusion_matrix(labels, preds, labels=[0, 1])

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }


def evaluate_transformer_model(
    model_path: Path,
    benchmark_path: Path = BENCHMARK_PATH,
    tokenizer_path: Path | None = None,
    runtime: str = "auto",
    max_len: int = 24,
) -> dict[str, float]:
    metrics = importlib.import_module("sklearn.metrics")

    from .predict_transformer import predict_probabilities_transformer

    rows = load_benchmark_rows(benchmark_path)
    if not rows:
        raise ValueError(f"Benchmark is empty: {benchmark_path}")

    words = [word for word, _ in rows]
    labels = [label for _, label in rows]
    probs = predict_probabilities_transformer(
        words=words,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_len=max_len,
        runtime=runtime,
    )
    preds = [1 if prob >= 0.5 else 0 for prob in probs]

    acc = metrics.accuracy_score(labels, preds)
    macro_f1 = metrics.f1_score(labels, preds, average="macro")
    cm = metrics.confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
        "probs": probs,
        "labels": labels,
    }

import argparse
import csv
import datetime as dt
import importlib
import json
from pathlib import Path

from .config import (
    DATASET_PATH,
    ENGLISH_WORDS_PATH,
    MODEL_PATH,
    NON_ENGLISH_WORDS_PATH,
    VECTORIZER_PATH,
)
from .data_prep import build_dataset
from .features import build_vectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
LAST_TRAIN_METRICS_PATH = REPORTS_DIR / "last_train_metrics.json"


def _load_dataset(path: Path) -> tuple[list[str], list[int]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    words: list[str] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            words.append(row["word"])
            labels.append(int(row["label"]))
    return words, labels


def train_and_save(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, float | int | str]:
    joblib = importlib.import_module("joblib")
    linear_model = importlib.import_module("sklearn.linear_model")
    metrics = importlib.import_module("sklearn.metrics")
    model_selection = importlib.import_module("sklearn.model_selection")

    words, labels = _load_dataset(dataset_path)

    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        words,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = linear_model.LogisticRegression(max_iter=200, random_state=random_state)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    accuracy = metrics.accuracy_score(y_test, preds)
    macro_f1 = metrics.f1_score(y_test, preds, average="macro")
    cm = metrics.confusion_matrix(y_test, preds, labels=[0, 1])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print(metrics.classification_report(y_test, preds, digits=3))
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Saved model to: {model_path}")
    print(f"Saved vectorizer to: {vectorizer_path}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    train_metrics = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
        "dataset_rows": len(words),
        "model_path": str(model_path),
        "vectorizer_path": str(vectorizer_path),
    }
    LAST_TRAIN_METRICS_PATH.write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")

    return train_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train English-vs-non-English word classifier")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--english", type=Path, default=ENGLISH_WORDS_PATH)
    parser.add_argument("--non-english", type=Path, default=NON_ENGLISH_WORDS_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_PATH)
    parser.add_argument("--vectorizer-out", type=Path, default=VECTORIZER_PATH)
    args = parser.parse_args()

    if not args.dataset.exists():
        build_dataset(args.english, args.non_english, args.dataset)

    train_and_save(args.dataset, args.model_out, args.vectorizer_out)


if __name__ == "__main__":
    main()

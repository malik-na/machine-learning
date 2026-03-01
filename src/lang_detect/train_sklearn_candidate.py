import csv
import importlib
import json
from pathlib import Path

from .config import DATASET_PATH
from .features import build_vectorizer


def _load_rows(dataset_path: Path, excluded_words: set[str] | None = None) -> tuple[list[str], list[int]]:
    excluded = excluded_words or set()
    words: list[str] = []
    labels: list[int] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = row["word"].strip().lower()
            if not word or word in excluded:
                continue
            words.append(word)
            labels.append(int(row["label"]))
    return words, labels


def train_sklearn_candidate(
    output_dir: Path,
    dataset_path: Path = DATASET_PATH,
    excluded_words: set[str] | None = None,
    random_state: int = 42,
    test_size: float = 0.2,
) -> dict[str, float | int | str | dict]:
    joblib = importlib.import_module("joblib")
    linear_model = importlib.import_module("sklearn.linear_model")
    metrics = importlib.import_module("sklearn.metrics")
    model_selection = importlib.import_module("sklearn.model_selection")

    words, labels = _load_rows(dataset_path, excluded_words=excluded_words)
    if len(words) < 10:
        raise ValueError("Not enough rows to train sklearn candidate after benchmark exclusion")

    X_train, X_valid, y_train, y_valid = model_selection.train_test_split(
        words,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_valid_vec = vectorizer.transform(X_valid)

    model = linear_model.LogisticRegression(max_iter=300, random_state=random_state)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_valid_vec)
    acc = metrics.accuracy_score(y_valid, preds)
    macro_f1 = metrics.f1_score(y_valid, preds, average="macro")
    cm = metrics.confusion_matrix(y_valid, preds, labels=[0, 1])

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    vectorizer_path = output_dir / "vectorizer.joblib"
    params_path = output_dir / "params.json"

    params = {
        "model": "LogisticRegression",
        "max_iter": 300,
        "random_state": random_state,
        "vectorizer": {"analyzer": "char_wb", "ngram_range": [2, 5], "lowercase": True},
    }

    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")

    return {
        "model_family": "sklearn",
        "model_path": str(model_path),
        "vectorizer_path": str(vectorizer_path),
        "params_path": str(params_path),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
        "params": params,
    }

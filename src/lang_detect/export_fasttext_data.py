import argparse
import csv
import importlib
from pathlib import Path

from .config import DATASET_PATH, FASTTEXT_TRAIN_PATH, FASTTEXT_VALID_PATH
from .data_prep import build_dataset


def _to_label(value: int) -> str:
    return "__label__en" if value == 1 else "__label__non_en"


def _clean_word(word: str) -> str:
    return " ".join(word.strip().lower().split())


def _load_rows(dataset_path: Path) -> tuple[list[str], list[int]]:
    words: list[str] = []
    labels: list[int] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            word = _clean_word(row["word"])
            if not word:
                continue
            words.append(word)
            labels.append(int(row["label"]))
    return words, labels


def export_fasttext_data(
    dataset_path: Path = DATASET_PATH,
    train_path: Path = FASTTEXT_TRAIN_PATH,
    valid_path: Path = FASTTEXT_VALID_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    excluded_words: set[str] | None = None,
) -> dict[str, int]:
    model_selection = importlib.import_module("sklearn.model_selection")

    if not dataset_path.exists():
        build_dataset(output_path=dataset_path)

    words, labels = _load_rows(dataset_path)
    if excluded_words:
        filtered_words: list[str] = []
        filtered_labels: list[int] = []
        for word, label in zip(words, labels):
            if word in excluded_words:
                continue
            filtered_words.append(word)
            filtered_labels.append(label)
        words = filtered_words
        labels = filtered_labels

    if len(words) < 4:
        raise ValueError("Not enough rows to export fastText data after benchmark exclusion")
    if len(set(labels)) < 2:
        raise ValueError("Need at least two classes to export fastText data")

    X_train, X_valid, y_train, y_valid = model_selection.train_test_split(
        words,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    train_path.parent.mkdir(parents=True, exist_ok=True)
    valid_path.parent.mkdir(parents=True, exist_ok=True)

    with train_path.open("w", encoding="utf-8") as f:
        for word, label in zip(X_train, y_train):
            f.write(f"{_to_label(label)} {word}\n")

    with valid_path.open("w", encoding="utf-8") as f:
        for word, label in zip(X_valid, y_valid):
            f.write(f"{_to_label(label)} {word}\n")

    return {"train_rows": len(X_train), "valid_rows": len(X_valid)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export train/valid files in fastText format")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--train-out", type=Path, default=FASTTEXT_TRAIN_PATH)
    parser.add_argument("--valid-out", type=Path, default=FASTTEXT_VALID_PATH)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    counts = export_fasttext_data(
        dataset_path=args.dataset,
        train_path=args.train_out,
        valid_path=args.valid_out,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print(f"Wrote train file: {args.train_out}")
    print(f"Wrote valid file: {args.valid_out}")
    print(f"Train rows: {counts['train_rows']}")
    print(f"Valid rows: {counts['valid_rows']}")


if __name__ == "__main__":
    main()

import argparse
import csv
import re
from pathlib import Path

from .config import DATASET_PATH, ENGLISH_WORDS_PATH, NON_ENGLISH_WORDS_PATH


def _clean_word(word: str) -> str:
    word = word.strip().lower()
    return re.sub(r"\s+", "", word)


def _load_words(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Word list not found: {path}")

    words = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            cleaned = _clean_word(line)
            if cleaned:
                words.append(cleaned)
    return words


def build_dataset(
    english_path: Path = ENGLISH_WORDS_PATH,
    non_english_path: Path = NON_ENGLISH_WORDS_PATH,
    output_path: Path = DATASET_PATH,
) -> Path:
    english_words = _load_words(english_path)
    non_english_words = _load_words(non_english_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "label"])
        writer.writerows((w, 1) for w in english_words)
        writer.writerows((w, 0) for w in non_english_words)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build labeled word dataset")
    parser.add_argument("--english", type=Path, default=ENGLISH_WORDS_PATH)
    parser.add_argument("--non-english", type=Path, default=NON_ENGLISH_WORDS_PATH)
    parser.add_argument("--output", type=Path, default=DATASET_PATH)
    args = parser.parse_args()

    path = build_dataset(args.english, args.non_english, args.output)
    print(f"Wrote dataset to: {path}")


if __name__ == "__main__":
    main()

import argparse
import importlib
from pathlib import Path

from .config import FASTTEXT_MODEL_PATH
from .model_registry import resolve_active_artifact


def predict_word_fasttext(word: str, model_path: Path | None = None) -> tuple[str, float]:
    if model_path is None:
        model_path, _ = resolve_active_artifact("fasttext", FASTTEXT_MODEL_PATH)

    if not model_path.exists():
        raise FileNotFoundError(f"fastText model not found: {model_path}")

    fasttext = importlib.import_module("fasttext")
    model = fasttext.load_model(str(model_path))

    pred = model.f.predict(word.strip().lower(), 1, 0.0, "strict")
    probability, label = pred[0]
    probability = float(probability)
    return label, probability


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict if a word is English using fastText")
    parser.add_argument("--word", required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()

    label, probability = predict_word_fasttext(args.word, args.model)
    human_label = "ENGLISH" if label == "__label__en" else "NON_ENGLISH"

    print(f"Word: {args.word}")
    print(f"Prediction: {human_label}")
    print(f"Label: {label}")
    print(f"Confidence: {probability:.3f}")


if __name__ == "__main__":
    main()

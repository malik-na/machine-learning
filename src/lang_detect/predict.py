import argparse
import importlib
from pathlib import Path

from .config import MODEL_PATH, VECTORIZER_PATH
from .model_registry import resolve_active_artifact


def predict_word(
    word: str,
    model_path: Path | None = None,
    vectorizer_path: Path | None = None,
) -> tuple[int, float]:
    if model_path is None or vectorizer_path is None:
        model_path, vectorizer_path = resolve_active_artifact("sklearn", MODEL_PATH, VECTORIZER_PATH)

    if not model_path.exists() or vectorizer_path is None or not vectorizer_path.exists():
        raise FileNotFoundError("Model artifacts not found. Run training first.")

    joblib = importlib.import_module("joblib")
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    features = vectorizer.transform([word.strip().lower()])
    label = int(model.predict(features)[0])
    proba = float(model.predict_proba(features)[0][1])
    return label, proba


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict if a word is English")
    parser.add_argument("--word", required=True, help="Word to classify")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--vectorizer", type=Path)
    args = parser.parse_args()

    label, probability = predict_word(args.word, args.model, args.vectorizer)
    predicted = "ENGLISH" if label == 1 else "NON_ENGLISH"

    print(f"Word: {args.word}")
    print(f"Prediction: {predicted}")
    print(f"P(English): {probability:.3f}")


if __name__ == "__main__":
    main()

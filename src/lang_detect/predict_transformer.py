import argparse
from pathlib import Path

from .calibrate import apply_temperature, load_calibration
from .config import (
    TRANSFORMER_CALIBRATION_PATH,
    TRANSFORMER_CHECKPOINT_DIR,
    TRANSFORMER_MODEL_INT8_ONNX_PATH,
    TRANSFORMER_MODEL_ONNX_PATH,
)
from .model_registry import resolve_active_artifact


def _require_module(name: str):
    import importlib

    return importlib.import_module(name)


def _guess_runtime(model_path: Path) -> str:
    if model_path.suffix == ".onnx":
        return "onnx"
    return "pytorch"


def _load_default_model_path() -> Path:
    candidate, _ = resolve_active_artifact(
        expected_family="transformer",
        fallback_model_path=TRANSFORMER_MODEL_INT8_ONNX_PATH,
    )
    if candidate.exists():
        return candidate
    if TRANSFORMER_MODEL_ONNX_PATH.exists():
        return TRANSFORMER_MODEL_ONNX_PATH
    return TRANSFORMER_CHECKPOINT_DIR


def _resolve_tokenizer_dir(model_path: Path, tokenizer_path: Path | None) -> Path:
    if tokenizer_path is not None:
        return tokenizer_path
    if model_path.is_dir():
        return model_path
    if model_path.parent.name.startswith("checkpoint"):
        return model_path.parent
    if TRANSFORMER_CHECKPOINT_DIR.exists():
        return TRANSFORMER_CHECKPOINT_DIR
    return model_path.parent


def predict_probabilities_transformer(
    words: list[str],
    model_path: Path | None = None,
    tokenizer_path: Path | None = None,
    max_len: int = 24,
    runtime: str = "auto",
) -> list[float]:
    if not words:
        return []

    resolved_model = model_path or _load_default_model_path()
    mode = _guess_runtime(resolved_model) if runtime == "auto" else runtime
    tokenizer_dir = _resolve_tokenizer_dir(resolved_model, tokenizer_path)

    if mode == "onnx":
        ort = _require_module("onnxruntime")
        np = _require_module("numpy")
        transformers = _require_module("transformers")

        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_dir)
        session = ort.InferenceSession(str(resolved_model), providers=["CPUExecutionProvider"])

        enc = tokenizer(
            words,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="np",
        )
        feeds = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        outputs = session.run(None, feeds)
        logits = outputs[0]
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        return [float(prob) for prob in probs[:, 1].tolist()]

    torch = _require_module("torch")
    transformers = _require_module("transformers")

    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_dir)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(resolved_model)
    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for word in words:
            enc = tokenizer(
                [word],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            probs.append(float(prob))
    return probs


def predict_word_transformer(
    word: str,
    model_path: Path | None = None,
    tokenizer_path: Path | None = None,
    calibration_path: Path | None = TRANSFORMER_CALIBRATION_PATH,
    max_len: int = 24,
    runtime: str = "auto",
) -> tuple[int, float]:
    prob = predict_probabilities_transformer(
        words=[word.strip().lower()],
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        max_len=max_len,
        runtime=runtime,
    )[0]

    threshold = 0.5
    if calibration_path is not None and calibration_path.exists():
        calibration = load_calibration(calibration_path)
        prob = apply_temperature(prob, calibration["temperature"])
        threshold = calibration["threshold"]

    return (1 if prob >= threshold else 0), float(prob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict with transformer English-vs-non-English model")
    parser.add_argument("--word", required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--calibration", type=Path, default=TRANSFORMER_CALIBRATION_PATH)
    parser.add_argument("--max-len", type=int, default=24)
    parser.add_argument("--runtime", choices=["auto", "onnx", "pytorch"], default="auto")
    args = parser.parse_args()

    label, probability = predict_word_transformer(
        word=args.word,
        model_path=args.model,
        tokenizer_path=args.tokenizer,
        calibration_path=args.calibration,
        max_len=args.max_len,
        runtime=args.runtime,
    )
    print(f"Word: {args.word}")
    print(f"Prediction: {'ENGLISH' if label == 1 else 'NON_ENGLISH'}")
    print(f"P(English): {probability:.4f}")


if __name__ == "__main__":
    main()

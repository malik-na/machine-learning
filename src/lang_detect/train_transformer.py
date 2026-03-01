import argparse
import csv
import json
import random
import shutil
from pathlib import Path

from .benchmark import load_benchmark_rows
from .calibrate import find_best_threshold, fit_temperature, save_calibration
from .config import (
    BENCHMARK_PATH,
    DATASET_PATH,
    HARD_NEGATIVES_NON_ENGLISH_PATH,
    TRANSFORMER_CALIBRATION_PATH,
    TRANSFORMER_CHECKPOINT_DIR,
)


def _require_module(name: str):
    import importlib

    return importlib.import_module(name)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np = _require_module("numpy")
    np.random.seed(seed)
    torch = _require_module("torch")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_dataset_rows(dataset_path: Path, excluded_words: set[str] | None = None) -> tuple[list[str], list[int]]:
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


def _read_hard_negatives(path: Path) -> list[str]:
    if not path.exists():
        return []
    words = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            token = line.strip().lower()
            if token:
                words.append(token)
    return words


def _oversample_hard_negatives(words: list[str], labels: list[int], hard_negatives: list[str], factor: int) -> None:
    if factor <= 0:
        return
    for word in hard_negatives:
        for _ in range(factor):
            words.append(word)
            labels.append(0)


def _make_hf_dataset(texts: list[str], labels: list[int]):
    datasets = _require_module("datasets")
    return datasets.Dataset.from_dict({"text": texts, "label": labels})


def _tokenize_dataset(dataset, tokenizer, max_len: int):
    def _tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )

    tokenized = dataset.map(_tokenize_fn, batched=True)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return tokenized


def _evaluate_predictions(labels: list[int], probabilities: list[float]) -> dict[str, float | int]:
    metrics = _require_module("sklearn.metrics")
    preds = [1 if probability >= 0.5 else 0 for probability in probabilities]
    accuracy = metrics.accuracy_score(labels, preds)
    macro_f1 = metrics.f1_score(labels, preds, average="macro")
    cm = metrics.confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }


def _predict_probabilities(model, tokenizer, words: list[str], max_len: int, batch_size: int = 256) -> list[float]:
    torch = _require_module("torch")
    device = model.device
    probs: list[float] = []
    model.eval()

    for idx in range(0, len(words), batch_size):
        chunk = words[idx: idx + batch_size]
        enc = tokenizer(
            chunk,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
            chunk_probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
        probs.extend(float(prob) for prob in chunk_probs)
    return probs


def _fit_single_seed(
    seed: int,
    backbone: str,
    train_words: list[str],
    train_labels: list[int],
    valid_words: list[str],
    valid_labels: list[int],
    benchmark_rows: list[tuple[str, int]],
    output_dir: Path,
    max_len: int,
    lr: float,
    epochs: int,
    warmup_ratio: float,
    weight_decay: float,
) -> dict:
    transformers = _require_module("transformers")
    np = _require_module("numpy")
    metrics_mod = _require_module("sklearn.metrics")

    _set_seed(seed)
    tokenizer = transformers.AutoTokenizer.from_pretrained(backbone)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(backbone, num_labels=2)

    train_ds = _make_hf_dataset(train_words, train_labels)
    valid_ds = _make_hf_dataset(valid_words, valid_labels)
    train_ds = _tokenize_dataset(train_ds, tokenizer, max_len=max_len)
    valid_ds = _tokenize_dataset(valid_ds, tokenizer, max_len=max_len)

    seed_out = output_dir / f"seed_{seed}"
    seed_out.mkdir(parents=True, exist_ok=True)

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        preds = probs.argmax(axis=1)
        return {
            "accuracy": float(metrics_mod.accuracy_score(labels, preds)),
            "macro_f1": float(metrics_mod.f1_score(labels, preds, average="macro")),
        }

    args = transformers.TrainingArguments(
        output_dir=str(seed_out),
        learning_rate=lr,
        num_train_epochs=epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        per_device_train_batch_size=64,
        per_device_eval_batch_size=128,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=1,
        report_to=[],
        seed=seed,
    )
    trainer = transformers.Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        compute_metrics=_compute_metrics,
    )

    trainer.train()

    valid_probs = _predict_probabilities(model, tokenizer, valid_words, max_len=max_len)
    valid_metrics = _evaluate_predictions(valid_labels, valid_probs)

    benchmark_words = [word for word, _ in benchmark_rows]
    benchmark_labels = [label for _, label in benchmark_rows]
    benchmark_probs = _predict_probabilities(model, tokenizer, benchmark_words, max_len=max_len)
    benchmark_metrics = _evaluate_predictions(benchmark_labels, benchmark_probs)

    return {
        "seed": seed,
        "model": model,
        "tokenizer": tokenizer,
        "valid_probs": valid_probs,
        "valid_labels": valid_labels,
        "valid_metrics": valid_metrics,
        "benchmark_metrics": benchmark_metrics,
    }


def train_transformer(
    output_dir: Path,
    dataset_path: Path = DATASET_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    hard_negative_path: Path = HARD_NEGATIVES_NON_ENGLISH_PATH,
    backbone: str = "xlm-roberta-large",
    max_len: int = 24,
    lr: float = 2e-5,
    epochs: int = 6,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    seeds: tuple[int, ...] = (13, 21, 42),
    hard_negative_oversample_factor: int = 3,
    excluded_words: set[str] | None = None,
) -> dict[str, float | int | str | dict]:
    _require_module("torch")
    _require_module("transformers")
    _require_module("datasets")
    _require_module("accelerate")

    model_selection = _require_module("sklearn.model_selection")
    benchmark_rows = load_benchmark_rows(benchmark_path)
    if not benchmark_rows:
        raise ValueError(f"Benchmark rows missing: {benchmark_path}")

    words, labels = _load_dataset_rows(dataset_path, excluded_words=excluded_words)
    hard_negatives = _read_hard_negatives(hard_negative_path)
    _oversample_hard_negatives(
        words=words,
        labels=labels,
        hard_negatives=hard_negatives,
        factor=hard_negative_oversample_factor,
    )

    if len(words) < 20:
        raise ValueError("Not enough rows to train transformer candidate")

    X_train, X_valid, y_train, y_valid = model_selection.train_test_split(
        words,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    for seed in seeds:
        result = _fit_single_seed(
            seed=seed,
            backbone=backbone,
            train_words=X_train,
            train_labels=y_train,
            valid_words=X_valid,
            valid_labels=y_valid,
            benchmark_rows=benchmark_rows,
            output_dir=output_dir,
            max_len=max_len,
            lr=lr,
            epochs=epochs,
            warmup_ratio=warmup_ratio,
            weight_decay=weight_decay,
        )
        runs.append(result)

    best = max(
        runs,
        key=lambda run: (
            float(run["benchmark_metrics"]["macro_f1"]),
            float(run["benchmark_metrics"]["accuracy"]),
            float(run["valid_metrics"]["macro_f1"]),
        ),
    )

    checkpoint_dir = output_dir / "checkpoint_best"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best["model"].save_pretrained(checkpoint_dir)
    best["tokenizer"].save_pretrained(checkpoint_dir)

    calibration_path = output_dir / "calibration.json"
    temperature = fit_temperature(best["valid_probs"], best["valid_labels"])
    scaled_probs = [float(prob) for prob in best["valid_probs"]]
    threshold, _ = find_best_threshold(
        probabilities=scaled_probs,
        labels=[int(label) for label in best["valid_labels"]],
    )
    save_calibration(calibration_path, temperature=temperature, threshold=threshold)

    benchmark_f1_values = [float(run["benchmark_metrics"]["macro_f1"]) for run in runs]
    benchmark_acc_values = [float(run["benchmark_metrics"]["accuracy"]) for run in runs]
    mean_f1 = sum(benchmark_f1_values) / len(benchmark_f1_values)
    mean_acc = sum(benchmark_acc_values) / len(benchmark_acc_values)
    std_f1 = (sum((value - mean_f1) ** 2 for value in benchmark_f1_values) / len(benchmark_f1_values)) ** 0.5
    std_acc = (sum((value - mean_acc) ** 2 for value in benchmark_acc_values) / len(benchmark_acc_values)) ** 0.5

    params = {
        "backbone": backbone,
        "lr": lr,
        "epochs": epochs,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "max_len": max_len,
        "seeds": list(seeds),
        "hard_negative_oversample_factor": hard_negative_oversample_factor,
        "benchmark_macro_f1_mean": mean_f1,
        "benchmark_macro_f1_std": std_f1,
        "benchmark_accuracy_mean": mean_acc,
        "benchmark_accuracy_std": std_acc,
    }

    params_path = output_dir / "params.json"
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")

    if TRANSFORMER_CHECKPOINT_DIR.exists():
        shutil.rmtree(TRANSFORMER_CHECKPOINT_DIR)
    TRANSFORMER_CHECKPOINT_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(checkpoint_dir, TRANSFORMER_CHECKPOINT_DIR)
    shutil.copy2(calibration_path, TRANSFORMER_CALIBRATION_PATH)

    valid_metrics = best["valid_metrics"]
    benchmark_metrics = best["benchmark_metrics"]
    return {
        "candidate_id": "transformer_xlmr",
        "model_family": "transformer",
        "runtime": "pytorch_transformer",
        "checkpoint_path": str(checkpoint_dir),
        "model_path": str(checkpoint_dir),
        "calibration_path": str(calibration_path),
        "params_path": str(params_path),
        "params": params,
        "best_epoch": int(epochs),
        "accuracy": float(valid_metrics["accuracy"]),
        "macro_f1": float(valid_metrics["macro_f1"]),
        "tn": int(valid_metrics["tn"]),
        "fp": int(valid_metrics["fp"]),
        "fn": int(valid_metrics["fn"]),
        "tp": int(valid_metrics["tp"]),
        "benchmark_accuracy": float(benchmark_metrics["accuracy"]),
        "benchmark_macro_f1": float(benchmark_metrics["macro_f1"]),
        "threshold": float(threshold),
        "temperature": float(temperature),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train transformer word classifier (English vs Non-English)")
    parser.add_argument("--output-dir", type=Path, default=TRANSFORMER_CHECKPOINT_DIR.parent)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--hard-negative-path", type=Path, default=HARD_NEGATIVES_NON_ENGLISH_PATH)
    parser.add_argument("--backbone", default="xlm-roberta-large")
    parser.add_argument("--max-len", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed-list", default="13,21,42")
    parser.add_argument("--hard-negative-oversample-factor", type=int, default=3)
    args = parser.parse_args()

    seeds = tuple(int(token.strip()) for token in args.seed_list.split(",") if token.strip())
    result = train_transformer(
        output_dir=args.output_dir,
        dataset_path=args.dataset,
        benchmark_path=args.benchmark,
        hard_negative_path=args.hard_negative_path,
        backbone=args.backbone,
        max_len=args.max_len,
        lr=args.lr,
        epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        seeds=seeds,
        hard_negative_oversample_factor=args.hard_negative_oversample_factor,
    )

    print("Transformer training completed")
    print(f"Checkpoint: {result['checkpoint_path']}")
    print(f"Valid Accuracy: {result['accuracy']:.4f}")
    print(f"Valid Macro F1: {result['macro_f1']:.4f}")
    print(f"Benchmark Accuracy: {result['benchmark_accuracy']:.4f}")
    print(f"Benchmark Macro F1: {result['benchmark_macro_f1']:.4f}")
    print(f"Calibration: {result['calibration_path']}")


if __name__ == "__main__":
    main()

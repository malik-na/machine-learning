import argparse
import importlib
import json
from pathlib import Path

from .config import FASTTEXT_MODEL_PATH, FASTTEXT_TRAIN_PATH, FASTTEXT_VALID_PATH
from .export_fasttext_data import export_fasttext_data


DEFAULT_FASTTEXT_PARAMS: dict[str, int | float] = {
    "lr": 0.6,
    "epochs": 12,
    "dim": 64,
    "word_ngrams": 2,
    "minn": 2,
    "maxn": 6,
    "bucket": 2_000_000,
    "threads": 1,
}


def _read_labeled_lines(path: Path) -> tuple[list[str], list[str]]:
    labels: list[str] = []
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label, text = line.split(" ", 1)
            labels.append(label)
            texts.append(text)
    return labels, texts


def _evaluate_model(model, valid_path: Path) -> dict[str, float]:
    metrics = importlib.import_module("sklearn.metrics")

    true_labels, texts = _read_labeled_lines(valid_path)
    pred_labels: list[str] = []
    for text in texts:
        pred = model.f.predict(text, 1, 0.0, "strict")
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


def _resolve_params(
    lr: float,
    epochs: int,
    dim: int,
    word_ngrams: int,
    minn: int,
    maxn: int,
    bucket: int,
    threads: int,
    base_params: dict[str, int | float] | None,
    param_profile: str | None,
) -> dict[str, int | float]:
    params = {
        "lr": lr,
        "epochs": epochs,
        "dim": dim,
        "word_ngrams": word_ngrams,
        "minn": minn,
        "maxn": maxn,
        "bucket": bucket,
        "threads": threads,
    }
    if base_params:
        params.update(base_params)

    profile = (param_profile or "exploit").strip().lower()
    if profile == "exploit":
        return params
    if profile == "explore":
        explored = dict(params)
        explored["lr"] = round(max(0.05, float(params["lr"]) * 0.85), 4)
        explored["dim"] = min(int(params["dim"]) + 16, 128)
        explored["word_ngrams"] = min(int(params["word_ngrams"]) + 1, 3)
        explored["bucket"] = max(int(params["bucket"]) // 2, 500_000)
        return explored

    try:
        custom = json.loads(param_profile or "{}")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON for --param-profile: {exc}") from exc

    if not isinstance(custom, dict):
        raise ValueError("Custom --param-profile JSON must be an object")

    resolved = dict(params)
    resolved.update(custom)
    return resolved


def train_fasttext(
    train_path: Path = FASTTEXT_TRAIN_PATH,
    valid_path: Path = FASTTEXT_VALID_PATH,
    model_out: Path = FASTTEXT_MODEL_PATH,
    lr: float = 0.6,
    epochs: int = 12,
    dim: int = 64,
    word_ngrams: int = 2,
    minn: int = 2,
    maxn: int = 6,
    bucket: int = 2_000_000,
    threads: int = 1,
    use_wandb: bool = True,
    wandb_project: str = "word-language-fasttext",
    wandb_mode: str = "offline",
    candidate_id: str = "fasttext",
    output_dir: Path | None = None,
    param_profile: str | None = None,
    base_params: dict[str, int | float] | None = None,
) -> dict[str, float | int | str | dict]:
    fasttext = importlib.import_module("fasttext")

    if not train_path.exists() or not valid_path.exists():
        export_fasttext_data(train_path=train_path, valid_path=valid_path)

    params = _resolve_params(
        lr=lr,
        epochs=epochs,
        dim=dim,
        word_ngrams=word_ngrams,
        minn=minn,
        maxn=maxn,
        bucket=bucket,
        threads=threads,
        base_params=base_params,
        param_profile=param_profile,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model_out = output_dir / "fasttext_model.bin"
        params_path = output_dir / "params.json"
    else:
        params_path = model_out.with_suffix(".params.json")

    run = None
    if use_wandb:
        try:
            wandb = importlib.import_module("wandb")
            run = wandb.init(
                project=wandb_project,
                mode=wandb_mode,
                config={"candidate_id": candidate_id, **params},
            )
        except Exception as exc:
            print(f"W&B disabled: {exc}")

    model = fasttext.train_supervised(
        input=str(train_path),
        lr=float(params["lr"]),
        epoch=int(params["epochs"]),
        wordNgrams=int(params["word_ngrams"]),
        dim=int(params["dim"]),
        minn=int(params["minn"]),
        maxn=int(params["maxn"]),
        bucket=int(params["bucket"]),
        thread=int(params["threads"]),
        loss="softmax",
    )

    eval_metrics = _evaluate_model(model, valid_path)
    print(
        f"candidate={candidate_id} "
        f"accuracy={eval_metrics['accuracy']:.4f} "
        f"macro_f1={eval_metrics['macro_f1']:.4f}"
    )

    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_out))
    params_path.write_text(json.dumps(params, indent=2), encoding="utf-8")

    if run is not None:
        run.log({
            "valid/accuracy": eval_metrics["accuracy"],
            "valid/macro_f1": eval_metrics["macro_f1"],
            "valid/tn": eval_metrics["tn"],
            "valid/fp": eval_metrics["fp"],
            "valid/fn": eval_metrics["fn"],
            "valid/tp": eval_metrics["tp"],
        })
        run.summary["candidate_id"] = candidate_id
        run.summary["best_epoch"] = int(params["epochs"])
        run.summary["best_accuracy"] = eval_metrics["accuracy"]
        run.summary["best_macro_f1"] = eval_metrics["macro_f1"]
        run.finish()

    print(f"Saved fastText model to: {model_out}")
    print(f"Params saved to: {params_path}")

    return {
        "candidate_id": candidate_id,
        "model_family": "fasttext",
        "model_path": str(model_out),
        "params_path": str(params_path),
        "params": params,
        "best_epoch": int(params["epochs"]),
        "accuracy": eval_metrics["accuracy"],
        "macro_f1": eval_metrics["macro_f1"],
        "tn": eval_metrics["tn"],
        "fp": eval_metrics["fp"],
        "fn": eval_metrics["fn"],
        "tp": eval_metrics["tp"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fastText word classifier with optional W&B logging")
    parser.add_argument("--train", type=Path, default=FASTTEXT_TRAIN_PATH)
    parser.add_argument("--valid", type=Path, default=FASTTEXT_VALID_PATH)
    parser.add_argument("--model-out", type=Path, default=FASTTEXT_MODEL_PATH)
    parser.add_argument("--lr", type=float, default=0.6)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--word-ngrams", type=int, default=2)
    parser.add_argument("--minn", type=int, default=2)
    parser.add_argument("--maxn", type=int, default=6)
    parser.add_argument("--bucket", type=int, default=2_000_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--candidate-id", default="fasttext")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--param-profile",
        default="exploit",
        help="exploit, explore, or JSON object of explicit params",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-project", default="word-language-fasttext")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="offline")
    args = parser.parse_args()

    train_fasttext(
        train_path=args.train,
        valid_path=args.valid,
        model_out=args.model_out,
        lr=args.lr,
        epochs=args.epochs,
        dim=args.dim,
        word_ngrams=args.word_ngrams,
        minn=args.minn,
        maxn=args.maxn,
        bucket=args.bucket,
        threads=args.threads,
        candidate_id=args.candidate_id,
        output_dir=args.output_dir,
        param_profile=args.param_profile,
        use_wandb=not args.no_wandb and args.wandb_mode != "disabled",
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
    )


if __name__ == "__main__":
    main()

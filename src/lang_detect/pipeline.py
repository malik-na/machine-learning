import argparse
import csv
import datetime as dt
import hashlib
import importlib
import json
import shutil
import unicodedata
from pathlib import Path

from .benchmark import (
    ensure_benchmark,
    evaluate_fasttext_model,
    evaluate_sklearn_model,
    evaluate_transformer_model,
    load_benchmark_rows,
    load_benchmark_words,
)
from .calibrate import apply_temperature, load_calibration
from .config import (
    BENCHMARK_MANIFEST_PATH,
    BENCHMARK_PATH,
    CANDIDATES_DIR,
    CHAMPION_MANIFEST_PATH,
    DATA_RAW_DIR,
    DATASET_PATH,
    FASTTEXT_MODEL_PATH,
    FASTTEXT_TRAIN_PATH,
    FASTTEXT_VALID_PATH,
    HARD_NEGATIVES_NON_ENGLISH_PATH,
    LIVE_WORD_BUFFER_PATH,
    MODEL_PATH,
    TRANSFORMER_CALIBRATION_PATH,
    TRANSFORMER_CHECKPOINT_DIR,
    TRANSFORMER_MODEL_INT8_ONNX_PATH,
    TRANSFORMER_MODEL_ONNX_PATH,
    VECTORIZER_PATH,
)
from .data_prep import build_dataset
from .download_dataset import DEFAULT_NON_ENGLISH_LANGS, build_wordfreq_dataset
from .export_fasttext_data import export_fasttext_data
from .export_onnx import export_transformer_to_onnx
from .live_corpus import fetch_live_word_augment
from .model_registry import (
    build_champion_manifest,
    evaluate_promotion,
    load_champion_manifest,
    write_champion_manifest,
)
from .predict_transformer import predict_probabilities_transformer
from .train_fasttext import DEFAULT_FASTTEXT_PARAMS, train_fasttext
from .train_sklearn_candidate import train_sklearn_candidate
from .train_transformer import train_transformer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
HISTORY_PATH = PROJECT_ROOT / "data" / "processed" / "training_history.csv"
METRICS_PLOT_PATH = REPORTS_DIR / "training_metrics.png"
FINGERPRINT_PATH = PROJECT_ROOT / "data" / "processed" / "data_fingerprint.json"

IMPROVEMENT_MIN_F1 = 0.005
MAX_ALLOWED_ACCURACY_DROP = 0.002

HISTORY_FIELDS = [
    "timestamp_utc",
    "english_words",
    "non_english_words",
    "dataset_rows",
    "best_epoch",
    "accuracy",
    "macro_f1",
    "delta_accuracy",
    "delta_macro_f1",
    "benchmark_accuracy",
    "benchmark_macro_f1",
    "delta_benchmark_accuracy",
    "delta_benchmark_macro_f1",
    "decision",
    "is_new_best",
    "status",
    "data_changed",
    "live_sample_word",
    "live_sample_lang",
    "tn",
    "fp",
    "fn",
    "tp",
    "data_fingerprint",
    "model_path",
    "candidate_id",
    "model_family",
    "promotion_decision",
    "promotion_reason",
    "promoted_model_path",
]


def _read_history(history_path: Path = HISTORY_PATH) -> list[dict[str, str]]:
    if not history_path.exists():
        return []

    with history_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _compute_data_fingerprint(ds_meta: dict) -> str:
    english_path = Path(ds_meta["english_output"])
    non_english_path = Path(ds_meta["non_english_output"])
    english_hash = _sha256_file(english_path)
    non_english_hash = _sha256_file(non_english_path)
    content = f"{english_hash}:{non_english_hash}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _read_previous_fingerprint(path: Path = FINGERPRINT_PATH) -> str | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload.get("fingerprint")


def _write_fingerprint(fingerprint: str, path: Path = FINGERPRINT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fingerprint": fingerprint,
        "updated_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _migrate_history_if_needed(history_path: Path = HISTORY_PATH) -> None:
    if not history_path.exists():
        return

    with history_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_fields = reader.fieldnames or []
        rows = list(reader)

    if existing_fields == HISTORY_FIELDS:
        return

    normalized_rows: list[dict[str, str]] = []
    for row in rows:
        normalized_rows.append({field: row.get(field, "") for field in HISTORY_FIELDS})

    with history_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(normalized_rows)


def _evaluate_validation_improvement(
    accuracy: float,
    macro_f1: float,
    history_rows: list[dict[str, str]],
) -> tuple[float, float, int]:
    prior_rows = [r for r in history_rows if r.get("status", "TRAINED") == "TRAINED" and r.get("macro_f1")]
    if not prior_rows:
        return 0.0, 0.0, 1

    best_row = max(prior_rows, key=lambda row: float(row["macro_f1"]))
    best_prior_accuracy = float(best_row["accuracy"])
    best_prior_macro_f1 = float(best_row["macro_f1"])

    delta_accuracy = accuracy - best_prior_accuracy
    delta_macro_f1 = macro_f1 - best_prior_macro_f1
    is_new_best = (
        1
        if delta_macro_f1 >= IMPROVEMENT_MIN_F1 and delta_accuracy >= -MAX_ALLOWED_ACCURACY_DROP
        else 0
    )
    return delta_accuracy, delta_macro_f1, is_new_best


def _append_history(row: dict[str, str | int | float], history_path: Path = HISTORY_PATH) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    _migrate_history_if_needed(history_path)
    exists = history_path.exists()

    with history_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def _render_graphs(history_path: Path = HISTORY_PATH, metrics_plot_path: Path = METRICS_PLOT_PATH) -> None:
    if not history_path.exists():
        return

    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg", force=True)
    pyplot = importlib.import_module("matplotlib.pyplot")

    runs: list[int] = []
    accs: list[float] = []
    f1s: list[float] = []

    with history_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            try:
                acc = float(row["accuracy"])
                f1 = float(row["macro_f1"])
            except (TypeError, ValueError):
                continue
            runs.append(idx)
            accs.append(acc)
            f1s.append(f1)

    if not runs:
        return

    metrics_plot_path.parent.mkdir(parents=True, exist_ok=True)
    pyplot.figure(figsize=(10, 5))
    pyplot.plot(runs, accs, marker="o", label="Accuracy")
    pyplot.plot(runs, f1s, marker="o", label="Macro F1")
    pyplot.title("Training Metrics Over Pipeline Runs")
    pyplot.xlabel("Run Number")
    pyplot.ylabel("Score")
    pyplot.ylim(0.0, 1.0)
    pyplot.grid(True, alpha=0.3)
    pyplot.legend()
    pyplot.tight_layout()
    pyplot.savefig(metrics_plot_path, dpi=160)
    pyplot.close()


def _default_live_buffer() -> dict:
    return {
        "version": 1,
        "updated_at_utc": "",
        "last_trained_fingerprint": "",
        "pending_english_words": [],
        "pending_non_english_words_by_lang": {},
    }


def _load_live_buffer(path: Path = LIVE_WORD_BUFFER_PATH) -> dict:
    if not path.exists():
        return _default_live_buffer()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return _default_live_buffer()
    merged = _default_live_buffer()
    merged.update(payload)
    return merged


def _save_live_buffer(buffer: dict, path: Path = LIVE_WORD_BUFFER_PATH) -> None:
    buffer["updated_at_utc"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(buffer, indent=2), encoding="utf-8")


def _script_bucket(ch: str) -> str:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "UNKNOWN"
    for bucket in (
        "LATIN",
        "CYRILLIC",
        "ARABIC",
        "DEVANAGARI",
        "BENGALI",
        "HAN",
        "HIRAGANA",
        "KATAKANA",
        "HANGUL",
    ):
        if bucket in name:
            return bucket
    return "OTHER"


def _is_valid_word(word: str) -> bool:
    token = word.strip().lower()
    if len(token) < 2 or len(token) > 30:
        return False
    if not any(ch.isalpha() for ch in token):
        return False
    if any(not (ch.isalpha() or ch in {"'", "-"}) for ch in token):
        return False
    buckets = {_script_bucket(ch) for ch in token if ch.isalpha()}
    return len(buckets) <= 1


def _accumulate_live_words(buffer: dict, live_data: dict) -> int:
    pending_english = set(buffer.get("pending_english_words", []))
    pending_non = {
        lang: set(words) for lang, words in buffer.get("pending_non_english_words_by_lang", {}).items()
    }

    added = 0
    non_english_vocab = set()
    for words in pending_non.values():
        non_english_vocab.update(words)

    for word in live_data.get("english_words", []):
        token = word.strip().lower()
        if not _is_valid_word(token):
            continue
        if token in non_english_vocab:
            continue
        if token not in pending_english:
            pending_english.add(token)
            added += 1

    for lang, words in live_data.get("non_english_words_by_lang", {}).items():
        lang_set = pending_non.setdefault(lang, set())
        for word in words:
            token = word.strip().lower()
            if not _is_valid_word(token):
                continue
            if token in pending_english:
                continue
            if token not in lang_set:
                lang_set.add(token)
                added += 1

    buffer["pending_english_words"] = sorted(pending_english)
    buffer["pending_non_english_words_by_lang"] = {
        lang: sorted(words) for lang, words in sorted(pending_non.items())
    }
    return added


def _pending_word_count(buffer: dict) -> int:
    vocab = set(buffer.get("pending_english_words", []))
    for lang_words in buffer.get("pending_non_english_words_by_lang", {}).values():
        for word in lang_words:
            vocab.add(f"non::{word}")
    return len(vocab)


def _buffer_live_seed_data(buffer: dict) -> dict:
    non_by_lang = {
        lang: list(words) for lang, words in buffer.get("pending_non_english_words_by_lang", {}).items()
    }
    return {
        "english_words": list(buffer.get("pending_english_words", [])),
        "non_english_words_by_lang": non_by_lang,
        "selected_non_english_langs": list(non_by_lang.keys()),
        "fetch_successes": 0,
        "fetch_failures": 0,
    }


def _pick_live_sample_word(live_data: dict) -> tuple[str, str]:
    english_words = list(live_data.get("english_words", []))
    if english_words:
        token = str(english_words[0]).strip().lower()
        if token:
            return token, "en"

    non_by_lang = dict(live_data.get("non_english_words_by_lang", {}))
    selected_langs = list(live_data.get("selected_non_english_langs", []))
    for lang in selected_langs:
        words = list(non_by_lang.get(lang, []))
        if words:
            token = str(words[0]).strip().lower()
            if token:
                return token, str(lang)

    for lang, words in sorted(non_by_lang.items()):
        if words:
            token = str(words[0]).strip().lower()
            if token:
                return token, str(lang)
    return "", ""


def _latest_trained(history_rows: list[dict[str, str]]) -> dict[str, str] | None:
    return next((row for row in reversed(history_rows) if row.get("status", "TRAINED") == "TRAINED"), None)


def _make_skipped_row(
    latest: dict[str, str],
    status: str,
    reason: str,
    data_fingerprint: str,
    data_changed: int,
    english_words: int,
    non_english_words: int,
    live_sample_word: str,
    live_sample_lang: str,
    decision: str = "NO_NEW_DATA",
) -> dict[str, str | int | float]:
    return {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "english_words": english_words,
        "non_english_words": non_english_words,
        "dataset_rows": int(latest.get("dataset_rows", 0) or 0),
        "best_epoch": int(latest.get("best_epoch", 0) or 0),
        "accuracy": float(latest.get("accuracy", 0.0) or 0.0),
        "macro_f1": float(latest.get("macro_f1", 0.0) or 0.0),
        "delta_accuracy": 0.0,
        "delta_macro_f1": 0.0,
        "benchmark_accuracy": float(latest.get("benchmark_accuracy", 0.0) or 0.0),
        "benchmark_macro_f1": float(latest.get("benchmark_macro_f1", 0.0) or 0.0),
        "delta_benchmark_accuracy": 0.0,
        "delta_benchmark_macro_f1": 0.0,
        "decision": decision,
        "is_new_best": 0,
        "status": status,
        "data_changed": data_changed,
        "live_sample_word": live_sample_word,
        "live_sample_lang": live_sample_lang,
        "tn": int(latest.get("tn", 0) or 0),
        "fp": int(latest.get("fp", 0) or 0),
        "fn": int(latest.get("fn", 0) or 0),
        "tp": int(latest.get("tp", 0) or 0),
        "data_fingerprint": data_fingerprint,
        "model_path": latest.get("model_path", ""),
        "candidate_id": "",
        "model_family": "",
        "promotion_decision": "SKIPPED",
        "promotion_reason": reason,
        "promoted_model_path": latest.get("promoted_model_path", latest.get("model_path", "")),
    }


def _select_best_candidate(candidates: list[dict]) -> dict:
    if not candidates:
        raise RuntimeError("No candidate models were trained")
    return max(
        candidates,
        key=lambda c: (
            float(c["benchmark_macro_f1"]),
            float(c["benchmark_accuracy"]),
            float(c["macro_f1"]),
            float(c["accuracy"]),
        ),
    )


def _english_ratio(english_words: int, non_english_words: int) -> float:
    total = english_words + non_english_words
    if total <= 0:
        return 0.5
    return english_words / total


def _predict_fasttext_probabilities(words: list[str], model_path: Path) -> list[float]:
    fasttext = importlib.import_module("fasttext")
    model = fasttext.load_model(str(model_path))
    probabilities: list[float] = []
    for word in words:
        pred = model.f.predict(word, 1, 0.0, "strict")
        probability = float(pred[0][0])
        label = pred[0][1]
        if label == "__label__non_en":
            probability = 1.0 - probability
        probabilities.append(probability)
    return probabilities


def _build_ensemble_candidate(
    transformer_candidate: dict,
    fasttext_candidate: dict,
    benchmark_path: Path,
    max_len: int,
    transformer_weight: float = 0.85,
    ambiguity_margin: float = 0.08,
) -> dict:
    metrics = importlib.import_module("sklearn.metrics")

    benchmark_rows = load_benchmark_rows(benchmark_path)
    words = [word for word, _ in benchmark_rows]
    labels = [int(label) for _, label in benchmark_rows]

    transformer_probs = predict_probabilities_transformer(
        words=words,
        model_path=Path(str(transformer_candidate["model_path"])),
        max_len=max_len,
    )
    fasttext_probs = _predict_fasttext_probabilities(
        words=words,
        model_path=Path(str(fasttext_candidate["model_path"])),
    )

    combined_probs: list[float] = []
    for t_prob, f_prob in zip(transformer_probs, fasttext_probs):
        if abs(t_prob - 0.5) < ambiguity_margin:
            merged = transformer_weight * t_prob + (1.0 - transformer_weight) * f_prob
        else:
            merged = t_prob
        combined_probs.append(float(merged))

    calibration_path = transformer_candidate.get("calibration_path")
    threshold = float(transformer_candidate.get("threshold", 0.5))
    if calibration_path:
        calibration = load_calibration(Path(str(calibration_path)))
        combined_probs = [apply_temperature(prob, calibration["temperature"]) for prob in combined_probs]
        threshold = calibration["threshold"]

    preds = [1 if prob >= threshold else 0 for prob in combined_probs]
    benchmark_accuracy = float(metrics.accuracy_score(labels, preds))
    benchmark_macro_f1 = float(metrics.f1_score(labels, preds, average="macro"))
    cm = metrics.confusion_matrix(labels, preds, labels=[0, 1])

    candidate = dict(transformer_candidate)
    candidate["candidate_id"] = "ensemble_transformer_fasttext"
    candidate["model_family"] = "ensemble"
    candidate["runtime"] = "onnx_transformer"
    candidate["accuracy"] = float(transformer_candidate["accuracy"])
    candidate["macro_f1"] = float(transformer_candidate["macro_f1"])
    candidate["benchmark_accuracy"] = benchmark_accuracy
    candidate["benchmark_macro_f1"] = benchmark_macro_f1
    candidate["tn"] = int(cm[0][0])
    candidate["fp"] = int(cm[0][1])
    candidate["fn"] = int(cm[1][0])
    candidate["tp"] = int(cm[1][1])
    return candidate


def run_pipeline(
    english_count: int = 100000,
    non_english_per_lang: int = 6000,
    langs: list[str] | None = None,
    strict_english: bool = True,
    drop_overlap_both: bool = True,
    wandb_mode: str = "offline",
    epochs: int = 12,
    only_if_new_data: bool = True,
    live_augment: bool = True,
    live_english_pages: int = 4,
    live_non_english_pages: int = 2,
    live_non_english_langs_per_run: int = 6,
    live_min_words_per_lang: int = 20,
    min_new_words_for_train: int = 500,
    max_class_ratio_drift: float = 0.03,
    promotion_policy: str = "benchmark_gate",
    benchmark_path: Path = BENCHMARK_PATH,
    benchmark_manifest_path: Path = BENCHMARK_MANIFEST_PATH,
    rebuild_benchmark: bool = False,
    enable_sklearn_challenger: bool = False,
    enable_transformer: bool = True,
    transformer_backbone: str = "xlm-roberta-large",
    transformer_epochs: int = 6,
    transformer_max_len: int = 24,
    use_ensemble: bool = True,
    hard_negative_path: Path = HARD_NEGATIVES_NON_ENGLISH_PATH,
    export_onnx: bool = True,
) -> dict[str, float | int | str]:
    history_rows = _read_history()
    latest = _latest_trained(history_rows)
    selected_langs = langs if langs is not None else DEFAULT_NON_ENGLISH_LANGS
    live_sample_word = ""
    live_sample_lang = ""

    live_buffer = _load_live_buffer()
    if live_augment:
        live_data = fetch_live_word_augment(
            non_english_langs=selected_langs,
            english_pages=live_english_pages,
            non_english_pages=live_non_english_pages,
            non_english_langs_per_run=live_non_english_langs_per_run,
        )
        live_sample_word, live_sample_lang = _pick_live_sample_word(live_data)
        _accumulate_live_words(live_buffer, live_data)
        _save_live_buffer(live_buffer)

        pending_count = _pending_word_count(live_buffer)
        if (
            only_if_new_data
            and latest is not None
            and pending_count < min_new_words_for_train
        ):
            row = _make_skipped_row(
                latest=latest,
                status="SKIPPED_LOW_NEW_DATA",
                reason=f"LOW_NEW_WORDS({pending_count}/{min_new_words_for_train})",
                data_fingerprint=latest.get("data_fingerprint", ""),
                data_changed=0,
                english_words=int(latest.get("english_words", 0) or 0),
                non_english_words=int(latest.get("non_english_words", 0) or 0),
                live_sample_word=live_sample_word,
                live_sample_lang=live_sample_lang,
            )
            _append_history(row)
            _render_graphs()
            return row

    live_seed_data = _buffer_live_seed_data(live_buffer) if live_augment else None
    ds_meta = build_wordfreq_dataset(
        english_count=english_count,
        non_english_per_lang=non_english_per_lang,
        non_english_langs=selected_langs,
        strict_english=strict_english,
        drop_overlap_both=drop_overlap_both,
        live_augment=live_augment,
        live_english_pages=live_english_pages,
        live_non_english_pages=live_non_english_pages,
        live_non_english_langs_per_run=live_non_english_langs_per_run,
        live_min_words_per_lang=live_min_words_per_lang,
        live_seed_data=live_seed_data,
        metadata_out=DATA_RAW_DIR / "dataset_metadata.json",
    )

    new_fingerprint = _compute_data_fingerprint(ds_meta)
    prev_fingerprint = _read_previous_fingerprint()
    data_changed = prev_fingerprint != new_fingerprint

    if only_if_new_data and not data_changed and latest is not None:
        row = _make_skipped_row(
            latest=latest,
            status="SKIPPED",
            reason="NO_NEW_DATA",
            data_fingerprint=new_fingerprint,
            data_changed=0,
            english_words=int(ds_meta["english_count_written"]),
            non_english_words=int(ds_meta["non_english_count_written"]),
            live_sample_word=live_sample_word,
            live_sample_lang=live_sample_lang,
        )
        _append_history(row)
        _render_graphs()
        return row

    if only_if_new_data and latest is not None and max_class_ratio_drift > 0:
        try:
            prev_english = int(latest.get("english_words", 0) or 0)
            prev_non_english = int(latest.get("non_english_words", 0) or 0)
        except (TypeError, ValueError):
            prev_english = 0
            prev_non_english = 0

        current_english = int(ds_meta["english_count_written"])
        current_non_english = int(ds_meta["non_english_count_written"])
        prev_ratio = _english_ratio(prev_english, prev_non_english)
        current_ratio = _english_ratio(current_english, current_non_english)
        ratio_delta = abs(current_ratio - prev_ratio)

        if ratio_delta > max_class_ratio_drift:
            row = _make_skipped_row(
                latest=latest,
                status="SKIPPED_CLASS_RATIO_DRIFT",
                reason=(
                    f"CLASS_RATIO_DRIFT({ratio_delta:.4f}>"
                    f"{max_class_ratio_drift:.4f};prev={prev_ratio:.4f};curr={current_ratio:.4f})"
                ),
                data_fingerprint=new_fingerprint,
                data_changed=1 if data_changed else 0,
                english_words=current_english,
                non_english_words=current_non_english,
                live_sample_word=live_sample_word,
                live_sample_lang=live_sample_lang,
                decision="DATA_DRIFT_GUARD",
            )
            _append_history(row)
            _render_graphs()
            return row

    build_dataset()

    ensure_benchmark(
        dataset_path=DATASET_PATH,
        benchmark_path=benchmark_path,
        manifest_path=benchmark_manifest_path,
        rebuild=rebuild_benchmark,
    )
    benchmark_words = load_benchmark_words(benchmark_path)
    export_fasttext_data(
        dataset_path=DATASET_PATH,
        train_path=FASTTEXT_TRAIN_PATH,
        valid_path=FASTTEXT_VALID_PATH,
        excluded_words=benchmark_words,
    )

    run_id = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    candidate_root = CANDIDATES_DIR / run_id
    champion_manifest = load_champion_manifest(CHAMPION_MANIFEST_PATH)

    champion_fasttext_params = dict(DEFAULT_FASTTEXT_PARAMS)
    if champion_manifest and champion_manifest.get("active", {}).get("model_family") == "fasttext":
        champion_fasttext_params.update(champion_manifest.get("params", {}))
    champion_fasttext_params["epochs"] = epochs

    candidates: list[dict] = []
    fasttext_candidates: list[dict] = []
    for profile in ("exploit", "explore"):
        candidate_id = f"fasttext_{profile}"
        candidate_dir = candidate_root / candidate_id
        fasttext_metrics = train_fasttext(
            train_path=FASTTEXT_TRAIN_PATH,
            valid_path=FASTTEXT_VALID_PATH,
            output_dir=candidate_dir,
            candidate_id=candidate_id,
            param_profile=profile,
            base_params=champion_fasttext_params,
            use_wandb=wandb_mode != "disabled",
            wandb_mode=wandb_mode,
            epochs=epochs,
        )
        benchmark_metrics = evaluate_fasttext_model(Path(str(fasttext_metrics["model_path"])), benchmark_path)
        candidate = dict(fasttext_metrics)
        candidate.update({
            "benchmark_accuracy": benchmark_metrics["accuracy"],
            "benchmark_macro_f1": benchmark_metrics["macro_f1"],
        })
        candidate["runtime"] = "fasttext"
        candidates.append(candidate)
        fasttext_candidates.append(candidate)

    if enable_transformer:
        try:
            candidate_id = "transformer_xlmr"
            candidate_dir = candidate_root / candidate_id
            transformer_metrics = train_transformer(
                output_dir=candidate_dir,
                dataset_path=DATASET_PATH,
                benchmark_path=benchmark_path,
                hard_negative_path=hard_negative_path,
                backbone=transformer_backbone,
                max_len=transformer_max_len,
                epochs=transformer_epochs,
                excluded_words=benchmark_words,
            )
            transformer_candidate = dict(transformer_metrics)
            checkpoint_path = Path(str(transformer_candidate["checkpoint_path"]))
            transformer_candidate["model_path"] = str(checkpoint_path)
            transformer_candidate["runtime"] = "pytorch_transformer"

            if export_onnx:
                export_metrics = export_transformer_to_onnx(
                    checkpoint_dir=checkpoint_path,
                    onnx_out=candidate_dir / "model.onnx",
                    int8_out=candidate_dir / "model.int8.onnx",
                    max_len=transformer_max_len,
                )
                model_path = export_metrics["int8_model_path"] or export_metrics["onnx_model_path"]
                if model_path:
                    transformer_candidate["model_path"] = model_path
                    transformer_candidate["runtime"] = "onnx_transformer"

            benchmark_metrics = evaluate_transformer_model(
                model_path=Path(str(transformer_candidate["model_path"])),
                benchmark_path=benchmark_path,
                tokenizer_path=checkpoint_path,
                runtime="onnx" if str(transformer_candidate["model_path"]).endswith(".onnx") else "pytorch",
                max_len=transformer_max_len,
            )
            transformer_candidate["benchmark_accuracy"] = benchmark_metrics["accuracy"]
            transformer_candidate["benchmark_macro_f1"] = benchmark_metrics["macro_f1"]
            candidates.append(transformer_candidate)

            if use_ensemble and fasttext_candidates:
                best_fasttext = _select_best_candidate(fasttext_candidates)
                ensemble_candidate = _build_ensemble_candidate(
                    transformer_candidate=transformer_candidate,
                    fasttext_candidate=best_fasttext,
                    benchmark_path=benchmark_path,
                    max_len=transformer_max_len,
                )
                candidates.append(ensemble_candidate)
        except Exception as exc:
            print(f"Transformer candidate skipped: {exc}")

    if enable_sklearn_challenger:
        candidate_id = "sklearn_challenger"
        candidate_dir = candidate_root / candidate_id
        sklearn_metrics = train_sklearn_candidate(
            output_dir=candidate_dir,
            dataset_path=DATASET_PATH,
            excluded_words=benchmark_words,
        )
        benchmark_metrics = evaluate_sklearn_model(
            model_path=Path(str(sklearn_metrics["model_path"])),
            vectorizer_path=Path(str(sklearn_metrics["vectorizer_path"])),
            benchmark_path=benchmark_path,
        )
        candidate = dict(sklearn_metrics)
        candidate["candidate_id"] = candidate_id
        candidate.update({
            "benchmark_accuracy": benchmark_metrics["accuracy"],
            "benchmark_macro_f1": benchmark_metrics["macro_f1"],
        })
        candidates.append(candidate)

    winner = _select_best_candidate(candidates)

    should_promote, promotion_reason, delta_benchmark_accuracy, delta_benchmark_macro_f1 = evaluate_promotion(
        policy=promotion_policy,
        candidate_benchmark_accuracy=float(winner["benchmark_accuracy"]),
        candidate_benchmark_macro_f1=float(winner["benchmark_macro_f1"]),
        champion_manifest=champion_manifest,
    )

    promoted_model_path = ""
    promoted_vectorizer_path = None
    promoted_runtime = None
    promoted_threshold = None
    promoted_calibration_path = None
    if should_promote:
        promoted_model_path = str(winner["model_path"])
        winner_family = str(winner.get("model_family", ""))
        promoted_runtime = winner.get("runtime")
        promoted_threshold = winner.get("threshold")
        promoted_calibration_path = winner.get("calibration_path")

        if winner_family == "fasttext":
            shutil.copy2(Path(promoted_model_path), FASTTEXT_MODEL_PATH)
            promoted_model_path = str(FASTTEXT_MODEL_PATH)
        elif winner_family == "sklearn":
            shutil.copy2(Path(promoted_model_path), MODEL_PATH)
            vectorizer = winner.get("vectorizer_path")
            if vectorizer:
                promoted_vectorizer_path = str(vectorizer)
                shutil.copy2(Path(promoted_vectorizer_path), VECTORIZER_PATH)
                promoted_vectorizer_path = str(VECTORIZER_PATH)
            promoted_model_path = str(MODEL_PATH)
            promoted_runtime = "sklearn"
        else:
            model_src = Path(promoted_model_path)
            if model_src.suffix == ".onnx":
                if model_src.name.endswith(".int8.onnx"):
                    shutil.copy2(model_src, TRANSFORMER_MODEL_INT8_ONNX_PATH)
                    promoted_model_path = str(TRANSFORMER_MODEL_INT8_ONNX_PATH)
                else:
                    shutil.copy2(model_src, TRANSFORMER_MODEL_ONNX_PATH)
                    promoted_model_path = str(TRANSFORMER_MODEL_ONNX_PATH)
                promoted_runtime = "onnx_transformer"
            else:
                promoted_model_path = str(model_src)
                promoted_runtime = "pytorch_transformer"

            checkpoint_path = winner.get("checkpoint_path")
            if checkpoint_path:
                cp_src = Path(str(checkpoint_path))
                if cp_src.exists():
                    if TRANSFORMER_CHECKPOINT_DIR.exists():
                        shutil.rmtree(TRANSFORMER_CHECKPOINT_DIR)
                    shutil.copytree(cp_src, TRANSFORMER_CHECKPOINT_DIR)

            calibration_path = winner.get("calibration_path")
            if calibration_path:
                cal_src = Path(str(calibration_path))
                if cal_src.exists():
                    TRANSFORMER_CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cal_src, TRANSFORMER_CALIBRATION_PATH)
                    promoted_calibration_path = str(TRANSFORMER_CALIBRATION_PATH)

        manifest = build_champion_manifest(
            run_id=run_id,
            model_family=str(winner["model_family"]),
            model_path=promoted_model_path,
            vectorizer_path=promoted_vectorizer_path,
            benchmark_accuracy=float(winner["benchmark_accuracy"]),
            benchmark_macro_f1=float(winner["benchmark_macro_f1"]),
            params=dict(winner.get("params", {})),
            runtime=str(promoted_runtime) if promoted_runtime else None,
            threshold=float(promoted_threshold) if promoted_threshold is not None else None,
            calibration_path=str(promoted_calibration_path) if promoted_calibration_path else None,
        )
        write_champion_manifest(manifest, CHAMPION_MANIFEST_PATH)
    else:
        if champion_manifest:
            promoted_model_path = champion_manifest.get("active", {}).get("model_path", "")

    delta_accuracy, delta_macro_f1, is_new_best = _evaluate_validation_improvement(
        accuracy=float(winner["accuracy"]),
        macro_f1=float(winner["macro_f1"]),
        history_rows=history_rows,
    )
    decision = "IMPROVED" if should_promote else "NO_IMPROVEMENT"

    dataset_rows = max(_count_lines(DATASET_PATH) - 1, 0)
    row = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "english_words": ds_meta["english_count_written"],
        "non_english_words": ds_meta["non_english_count_written"],
        "dataset_rows": dataset_rows,
        "best_epoch": int(winner.get("best_epoch", epochs)),
        "accuracy": float(winner["accuracy"]),
        "macro_f1": float(winner["macro_f1"]),
        "delta_accuracy": delta_accuracy,
        "delta_macro_f1": delta_macro_f1,
        "benchmark_accuracy": float(winner["benchmark_accuracy"]),
        "benchmark_macro_f1": float(winner["benchmark_macro_f1"]),
        "delta_benchmark_accuracy": delta_benchmark_accuracy,
        "delta_benchmark_macro_f1": delta_benchmark_macro_f1,
        "decision": decision,
        "is_new_best": is_new_best if should_promote else 0,
        "status": "TRAINED",
        "data_changed": 1 if data_changed else 0,
        "live_sample_word": live_sample_word,
        "live_sample_lang": live_sample_lang,
        "tn": int(winner["tn"]),
        "fp": int(winner["fp"]),
        "fn": int(winner["fn"]),
        "tp": int(winner["tp"]),
        "data_fingerprint": new_fingerprint,
        "model_path": str(winner["model_path"]),
        "candidate_id": str(winner.get("candidate_id", "")),
        "model_family": str(winner.get("model_family", "")),
        "promotion_decision": "PROMOTED" if should_promote else "NOT_PROMOTED",
        "promotion_reason": promotion_reason,
        "promoted_model_path": promoted_model_path,
    }

    _append_history(row)
    _write_fingerprint(new_fingerprint)

    live_buffer["pending_english_words"] = []
    live_buffer["pending_non_english_words_by_lang"] = {}
    live_buffer["last_trained_fingerprint"] = new_fingerprint
    _save_live_buffer(live_buffer)

    _render_graphs()
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run automated dataset + training pipeline")
    parser.add_argument("--english-count", type=int, default=100000)
    parser.add_argument("--non-english-per-lang", type=int, default=6000)
    parser.add_argument("--strict-english", action="store_true", default=True)
    parser.add_argument("--no-strict-english", action="store_false", dest="strict_english")
    parser.add_argument("--keep-overlap-both", action="store_false", dest="drop_overlap_both")
    parser.add_argument("--wandb-mode", choices=["offline", "online", "disabled"], default="offline")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--no-live-augment", action="store_true")
    parser.add_argument("--live-english-pages", type=int, default=4)
    parser.add_argument("--live-non-english-pages", type=int, default=2)
    parser.add_argument("--live-non-english-langs-per-run", type=int, default=6)
    parser.add_argument("--live-min-words-per-lang", type=int, default=20)
    parser.add_argument("--min-new-words-for-train", type=int, default=500)
    parser.add_argument("--max-class-ratio-drift", type=float, default=0.03)
    parser.add_argument(
        "--promotion-policy",
        choices=["benchmark_gate", "always_latest", "manual"],
        default="benchmark_gate",
    )
    parser.add_argument("--benchmark-path", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--benchmark-manifest-path", type=Path, default=BENCHMARK_MANIFEST_PATH)
    parser.add_argument("--rebuild-benchmark", action="store_true")
    parser.add_argument("--enable-sklearn-challenger", action="store_true")
    parser.add_argument("--enable-transformer", action="store_true", default=True)
    parser.add_argument("--no-enable-transformer", action="store_false", dest="enable_transformer")
    parser.add_argument("--transformer-backbone", default="xlm-roberta-large")
    parser.add_argument("--transformer-epochs", type=int, default=6)
    parser.add_argument("--transformer-max-len", type=int, default=24)
    parser.add_argument("--use-ensemble", action="store_true", default=True)
    parser.add_argument("--no-use-ensemble", action="store_false", dest="use_ensemble")
    parser.add_argument("--hard-negative-path", type=Path, default=HARD_NEGATIVES_NON_ENGLISH_PATH)
    parser.add_argument("--export-onnx", action="store_true", default=True)
    parser.add_argument("--no-export-onnx", action="store_false", dest="export_onnx")
    args = parser.parse_args()

    result = run_pipeline(
        english_count=args.english_count,
        non_english_per_lang=args.non_english_per_lang,
        strict_english=args.strict_english,
        drop_overlap_both=args.drop_overlap_both,
        wandb_mode=args.wandb_mode,
        epochs=args.epochs,
        only_if_new_data=not args.force_train,
        live_augment=not args.no_live_augment,
        live_english_pages=args.live_english_pages,
        live_non_english_pages=args.live_non_english_pages,
        live_non_english_langs_per_run=args.live_non_english_langs_per_run,
        live_min_words_per_lang=args.live_min_words_per_lang,
        min_new_words_for_train=args.min_new_words_for_train,
        max_class_ratio_drift=args.max_class_ratio_drift,
        promotion_policy=args.promotion_policy,
        benchmark_path=args.benchmark_path,
        benchmark_manifest_path=args.benchmark_manifest_path,
        rebuild_benchmark=args.rebuild_benchmark,
        enable_sklearn_challenger=args.enable_sklearn_challenger,
        enable_transformer=args.enable_transformer,
        transformer_backbone=args.transformer_backbone,
        transformer_epochs=args.transformer_epochs,
        transformer_max_len=args.transformer_max_len,
        use_ensemble=args.use_ensemble,
        hard_negative_path=args.hard_negative_path,
        export_onnx=args.export_onnx,
    )

    print("Pipeline run completed")
    print(f"Status: {result['status']}")
    print(f"Data changed: {result['data_changed']}")
    print(f"Candidate: {result['candidate_id']} ({result['model_family']})")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"Macro F1: {result['macro_f1']:.4f}")
    print(f"Benchmark Accuracy: {result['benchmark_accuracy']:.4f}")
    print(f"Benchmark Macro F1: {result['benchmark_macro_f1']:.4f}")
    print(f"Decision: {result['decision']}")
    print(f"Promotion: {result['promotion_decision']} ({result['promotion_reason']})")
    print(f"Delta Accuracy: {result['delta_accuracy']:+.4f}")
    print(f"Delta Macro F1: {result['delta_macro_f1']:+.4f}")
    print(f"Delta Benchmark Accuracy: {result['delta_benchmark_accuracy']:+.4f}")
    print(f"Delta Benchmark Macro F1: {result['delta_benchmark_macro_f1']:+.4f}")
    print(f"History CSV: {HISTORY_PATH}")
    print(f"Metrics graph: {METRICS_PLOT_PATH}")


if __name__ == "__main__":
    main()

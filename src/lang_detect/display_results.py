import argparse
import csv
import json
from pathlib import Path

from .predict import predict_word


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
HISTORY_PATH = PROJECT_ROOT / "data" / "processed" / "training_history.csv"
LAST_TRAIN_METRICS_PATH = REPORTS_DIR / "last_train_metrics.json"
METRICS_PLOT_PATH = REPORTS_DIR / "training_metrics.png"


def _line() -> str:
    return "=" * 72
def show_classic(word: str) -> None:
    print(_line())
    print("RMOD RESULTS")
    print(_line())

    if not LAST_TRAIN_METRICS_PATH.exists():
        print(f"Metrics file missing: {LAST_TRAIN_METRICS_PATH}")
        print("Run ./rmod first.")
        print(_line())
        return

    metrics = json.loads(LAST_TRAIN_METRICS_PATH.read_text(encoding="utf-8"))

    label, prob = predict_word(word)
    human = "ENGLISH" if label == 1 else "NON_ENGLISH"

    print(f"timestamp   : {metrics['timestamp_utc']}")
    print(f"dataset     : {int(metrics['dataset_rows']):,} rows")
    print(f"accuracy    : {float(metrics['accuracy']):.4f}")
    print(f"macro_f1    : {float(metrics['macro_f1']):.4f}")
    print(f"confusion   : tn={metrics['tn']} fp={metrics['fp']} fn={metrics['fn']} tp={metrics['tp']}")
    print("-")
    print(f"word        : {word}")
    print(f"prediction  : {human}")
    print(f"p_english   : {prob:.4f}")
    print("-")
    print(f"model       : {metrics['model_path']}")
    print(f"vectorizer  : {metrics['vectorizer_path']}")
    print(f"metrics     : {LAST_TRAIN_METRICS_PATH}")
    print(_line())


def _tiny_bar(value: float, width: int = 20) -> str:
    filled = int(max(0.0, min(1.0, value)) * width)
    return "#" * filled + "." * (width - filled)


def show_auto() -> None:
    print(_line())
    print("RMOD-AUTO RESULTS")
    print(_line())

    if not HISTORY_PATH.exists():
        print(f"History file missing: {HISTORY_PATH}")
        print("Run ./rmod-auto first.")
        print(_line())
        return

    with HISTORY_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("History file is empty.")
        print(_line())
        return

    latest = rows[-1]
    prev = rows[-2] if len(rows) > 1 else None

    acc = float(latest["accuracy"])
    f1 = float(latest["macro_f1"])
    bench_acc = float(latest.get("benchmark_accuracy", "0") or 0.0)
    bench_f1 = float(latest.get("benchmark_macro_f1", "0") or 0.0)
    acc_delta_best = float(latest.get("delta_accuracy", "0") or 0.0)
    f1_delta_best = float(latest.get("delta_macro_f1", "0") or 0.0)
    bench_acc_delta = float(latest.get("delta_benchmark_accuracy", "0") or 0.0)
    bench_f1_delta = float(latest.get("delta_benchmark_macro_f1", "0") or 0.0)

    acc_delta_prev = 0.0
    f1_delta_prev = 0.0
    if prev:
        acc_delta_prev = acc - float(prev["accuracy"])
        f1_delta_prev = f1 - float(prev["macro_f1"])

    decision = latest.get("decision", "UNKNOWN") or "UNKNOWN"
    is_new_best = latest.get("is_new_best", "")
    new_best_text = "YES" if str(is_new_best) == "1" else "NO"
    status = latest.get("status", "TRAINED") or "TRAINED"
    candidate_id = latest.get("candidate_id", "") or "N/A"
    model_family = latest.get("model_family", "") or "N/A"
    promotion_decision = latest.get("promotion_decision", "") or "N/A"
    promotion_reason = latest.get("promotion_reason", "") or "N/A"
    promoted_model_path = latest.get("promoted_model_path", "") or "N/A"
    data_changed = latest.get("data_changed", "")
    data_changed_text = "YES" if str(data_changed) == "1" else "NO"
    live_sample_word = (latest.get("live_sample_word", "") or "").strip()
    live_sample_lang = (latest.get("live_sample_lang", "") or "").strip()
    random_word_text = "N/A"
    if live_sample_word:
        random_word_text = (
            live_sample_word if not live_sample_lang else f"{live_sample_word} ({live_sample_lang})"
        )

    print(f"runs        : {len(rows)}")
    print(f"timestamp   : {latest['timestamp_utc']}")
    print(f"status      : {status}")
    print(f"data_changed: {data_changed_text}")
    print(f"random_word : {random_word_text}")
    print(f"dataset     : {int(latest['dataset_rows']):,} rows")
    print(f"accuracy    : {acc:.4f}")
    print(f"  delta_best: {acc_delta_best:+.4f}")
    print(f"  delta_prev: {acc_delta_prev:+.4f}")
    print(f"macro_f1    : {f1:.4f}")
    print(f"  delta_best: {f1_delta_best:+.4f}")
    print(f"  delta_prev: {f1_delta_prev:+.4f}")
    print(f"bench_acc   : {bench_acc:.4f}")
    print(f"  delta_chmp: {bench_acc_delta:+.4f}")
    print(f"bench_f1    : {bench_f1:.4f}")
    print(f"  delta_chmp: {bench_f1_delta:+.4f}")
    print(f"decision    : {decision}")
    print(f"new_best_f1 : {new_best_text}")
    print(f"candidate   : {candidate_id}")
    print(f"model_family: {model_family}")
    print(f"promotion   : {promotion_decision}")
    print(f"reason      : {promotion_reason}")
    print(f"confusion   : tn={latest['tn']} fp={latest['fp']} fn={latest['fn']} tp={latest['tp']}")
    print("-")
    print(f"acc_bar     : [{_tiny_bar(acc)}]")
    print(f"f1_bar      : [{_tiny_bar(f1)}]")
    print("-")
    print(f"active_model: {promoted_model_path}")
    print(f"history     : {HISTORY_PATH}")
    print(f"graph       : {METRICS_PLOT_PATH}")
    print(_line())


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretty-print model run results")
    parser.add_argument("--mode", choices=["classic", "auto"], required=True)
    parser.add_argument("--word", default="hello")
    args = parser.parse_args()

    if args.mode == "classic":
        show_classic(args.word)
    else:
        show_auto()


if __name__ == "__main__":
    main()

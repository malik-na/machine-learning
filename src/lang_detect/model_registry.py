import datetime as dt
import json
from pathlib import Path

from .config import CHAMPION_MANIFEST_PATH


PROMOTION_MIN_F1_DELTA = 0.002
PROMOTION_MAX_ACC_DROP = 0.001


def load_champion_manifest(path: Path = CHAMPION_MANIFEST_PATH) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def write_champion_manifest(payload: dict, path: Path = CHAMPION_MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def champion_benchmark_metrics(champion_manifest: dict | None) -> tuple[float | None, float | None]:
    if not champion_manifest:
        return None, None
    benchmark = champion_manifest.get("benchmark", {})
    acc = benchmark.get("accuracy")
    macro_f1 = benchmark.get("macro_f1")
    if acc is None or macro_f1 is None:
        return None, None
    return float(acc), float(macro_f1)


def evaluate_promotion(
    policy: str,
    candidate_benchmark_accuracy: float,
    candidate_benchmark_macro_f1: float,
    champion_manifest: dict | None,
    min_f1_delta: float = PROMOTION_MIN_F1_DELTA,
    max_accuracy_drop: float = PROMOTION_MAX_ACC_DROP,
) -> tuple[bool, str, float, float]:
    champion_acc, champion_f1 = champion_benchmark_metrics(champion_manifest)

    if policy == "manual":
        if champion_acc is None or champion_f1 is None:
            return False, "MANUAL_PROMOTION_REQUIRED_BASELINE", 0.0, 0.0
        return (
            False,
            "MANUAL_PROMOTION_REQUIRED",
            candidate_benchmark_accuracy - champion_acc,
            candidate_benchmark_macro_f1 - champion_f1,
        )

    if policy == "always_latest":
        if champion_acc is None or champion_f1 is None:
            return True, "PROMOTED_BASELINE", 0.0, 0.0
        return (
            True,
            "PROMOTED_ALWAYS_LATEST",
            candidate_benchmark_accuracy - champion_acc,
            candidate_benchmark_macro_f1 - champion_f1,
        )

    if champion_acc is None or champion_f1 is None:
        return True, "PROMOTED_BASELINE", 0.0, 0.0

    delta_acc = candidate_benchmark_accuracy - champion_acc
    delta_f1 = candidate_benchmark_macro_f1 - champion_f1

    if delta_f1 < min_f1_delta:
        return False, "REJECTED_F1_DELTA_TOO_LOW", delta_acc, delta_f1
    if delta_acc < -max_accuracy_drop:
        return False, "REJECTED_ACCURACY_DROP_TOO_HIGH", delta_acc, delta_f1
    return True, "PROMOTED_BENCHMARK_GATE", delta_acc, delta_f1


def build_champion_manifest(
    run_id: str,
    model_family: str,
    model_path: str,
    benchmark_accuracy: float,
    benchmark_macro_f1: float,
    params: dict,
    vectorizer_path: str | None = None,
    runtime: str | None = None,
    threshold: float | None = None,
    calibration_path: str | None = None,
) -> dict:
    payload = {
        "version": 1,
        "updated_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "active": {
            "run_id": run_id,
            "model_family": model_family,
            "model_path": model_path,
            "vectorizer_path": vectorizer_path,
            "runtime": runtime,
            "threshold": threshold,
            "calibration_path": calibration_path,
        },
        "benchmark": {
            "accuracy": benchmark_accuracy,
            "macro_f1": benchmark_macro_f1,
        },
        "params": params,
    }
    return payload


def resolve_active_artifact(
    expected_family: str,
    fallback_model_path: Path,
    fallback_vectorizer_path: Path | None = None,
    manifest_path: Path = CHAMPION_MANIFEST_PATH,
) -> tuple[Path, Path | None]:
    manifest = load_champion_manifest(manifest_path)
    if not manifest:
        return fallback_model_path, fallback_vectorizer_path

    active = manifest.get("active", {})
    family = active.get("model_family")
    model_path = active.get("model_path")
    vectorizer_path = active.get("vectorizer_path")

    if family != expected_family or not model_path:
        return fallback_model_path, fallback_vectorizer_path

    resolved_model = Path(model_path)
    resolved_vectorizer = Path(vectorizer_path) if vectorizer_path else fallback_vectorizer_path
    return resolved_model, resolved_vectorizer

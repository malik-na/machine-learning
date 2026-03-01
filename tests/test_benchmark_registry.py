import csv
from pathlib import Path

from src.lang_detect.benchmark import ensure_benchmark, load_benchmark_rows
from src.lang_detect.model_registry import (
    build_champion_manifest,
    evaluate_promotion,
    load_champion_manifest,
    resolve_active_artifact,
    write_champion_manifest,
)


def _write_dataset(path: Path, rows_per_label: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "label"])
        for idx in range(rows_per_label):
            writer.writerow([f"enword{idx}", 1])
        for idx in range(rows_per_label):
            writer.writerow([f"nonword{idx}", 0])


def test_benchmark_is_deterministic(tmp_path: Path) -> None:
    dataset_path = tmp_path / "words.csv"
    benchmark_path = tmp_path / "benchmark.csv"
    manifest_path = tmp_path / "benchmark_manifest.json"
    _write_dataset(dataset_path)

    ensure_benchmark(
        dataset_path=dataset_path,
        benchmark_path=benchmark_path,
        manifest_path=manifest_path,
        seed=20260228,
        rebuild=True,
    )
    first = benchmark_path.read_text(encoding="utf-8")

    ensure_benchmark(
        dataset_path=dataset_path,
        benchmark_path=benchmark_path,
        manifest_path=manifest_path,
        seed=20260228,
        rebuild=True,
    )
    second = benchmark_path.read_text(encoding="utf-8")

    assert first == second
    assert len(load_benchmark_rows(benchmark_path)) > 0


def test_promotion_gate_thresholds() -> None:
    champion_manifest = {
        "benchmark": {"accuracy": 0.90, "macro_f1": 0.90},
        "active": {"model_family": "fasttext", "model_path": "/tmp/model.bin"},
    }

    promote, reason, _, _ = evaluate_promotion(
        policy="benchmark_gate",
        candidate_benchmark_accuracy=0.8999,
        candidate_benchmark_macro_f1=0.905,
        champion_manifest=champion_manifest,
    )
    assert promote is True
    assert reason == "PROMOTED_BENCHMARK_GATE"

    promote, reason, _, _ = evaluate_promotion(
        policy="benchmark_gate",
        candidate_benchmark_accuracy=0.8990,
        candidate_benchmark_macro_f1=0.905,
        champion_manifest=champion_manifest,
    )
    assert promote is False
    assert reason == "REJECTED_ACCURACY_DROP_TOO_HIGH"

    promote, reason, _, _ = evaluate_promotion(
        policy="benchmark_gate",
        candidate_benchmark_accuracy=0.91,
        candidate_benchmark_macro_f1=0.9015,
        champion_manifest=champion_manifest,
    )
    assert promote is False
    assert reason == "REJECTED_F1_DELTA_TOO_LOW"


def test_registry_roundtrip_and_resolution(tmp_path: Path) -> None:
    manifest_path = tmp_path / "champion_manifest.json"
    model_path = tmp_path / "candidate.bin"
    model_path.write_bytes(b"fake")

    payload = build_champion_manifest(
        run_id="run123",
        model_family="fasttext",
        model_path=str(model_path),
        benchmark_accuracy=0.88,
        benchmark_macro_f1=0.87,
        params={"lr": 0.5},
    )
    write_champion_manifest(payload, manifest_path)

    loaded = load_champion_manifest(manifest_path)
    assert loaded is not None
    assert loaded["active"]["model_path"] == str(model_path)

    resolved_model, resolved_vectorizer = resolve_active_artifact(
        expected_family="fasttext",
        fallback_model_path=tmp_path / "fallback.bin",
        manifest_path=manifest_path,
    )
    assert resolved_model == model_path
    assert resolved_vectorizer is None

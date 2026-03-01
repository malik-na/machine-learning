import csv
from pathlib import Path

from src.lang_detect import pipeline


def test_pipeline_skips_on_low_new_words(monkeypatch) -> None:
    latest = {
        "timestamp_utc": "2026-02-28T00:00:00+00:00",
        "english_words": "100",
        "non_english_words": "100",
        "dataset_rows": "200",
        "best_epoch": "12",
        "accuracy": "0.88",
        "macro_f1": "0.87",
        "benchmark_accuracy": "0.86",
        "benchmark_macro_f1": "0.85",
        "tn": "10",
        "fp": "2",
        "fn": "1",
        "tp": "12",
        "model_path": "/tmp/model.bin",
        "data_fingerprint": "abc",
        "status": "TRAINED",
    }

    captured_rows: list[dict] = []
    buffer_store = {
        "version": 1,
        "updated_at_utc": "",
        "last_trained_fingerprint": "",
        "pending_english_words": [],
        "pending_non_english_words_by_lang": {},
    }

    monkeypatch.setattr(pipeline, "_read_history", lambda: [latest])
    monkeypatch.setattr(pipeline, "_append_history", lambda row: captured_rows.append(row))
    monkeypatch.setattr(pipeline, "_render_graphs", lambda: None)
    monkeypatch.setattr(pipeline, "_load_live_buffer", lambda: dict(buffer_store))
    monkeypatch.setattr(
        pipeline,
        "_save_live_buffer",
        lambda payload: buffer_store.update(payload),
    )
    monkeypatch.setattr(
        pipeline,
        "fetch_live_word_augment",
        lambda **_: {
            "english_words": ["hello"],
            "non_english_words_by_lang": {"es": ["hola"]},
            "selected_non_english_langs": ["es"],
            "fetch_successes": 1,
            "fetch_failures": 0,
        },
    )

    def _unexpected_build(*args, **kwargs):
        raise AssertionError("build_wordfreq_dataset should not run when skip gate triggers")

    monkeypatch.setattr(pipeline, "build_wordfreq_dataset", _unexpected_build)

    result = pipeline.run_pipeline(
        only_if_new_data=True,
        live_augment=True,
        min_new_words_for_train=500,
    )

    assert result["status"] == "SKIPPED_LOW_NEW_DATA"
    assert result["promotion_decision"] == "SKIPPED"
    assert "LOW_NEW_WORDS" in str(result["promotion_reason"])
    assert result["live_sample_word"] == "hello"
    assert result["live_sample_lang"] == "en"
    assert captured_rows


def test_history_migration_adds_new_columns(tmp_path: Path) -> None:
    history_path = tmp_path / "training_history.csv"
    with history_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_utc", "accuracy", "macro_f1", "status"])
        writer.writerow(["2026-02-28T00:00:00+00:00", "0.8", "0.79", "TRAINED"])

    pipeline._migrate_history_if_needed(history_path)

    with history_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert reader.fieldnames == pipeline.HISTORY_FIELDS
    assert rows[0]["accuracy"] == "0.8"
    assert rows[0]["promotion_reason"] == ""


def test_pipeline_skips_on_class_ratio_drift(monkeypatch) -> None:
    latest = {
        "timestamp_utc": "2026-02-28T00:00:00+00:00",
        "english_words": "98132",
        "non_english_words": "100524",
        "dataset_rows": "198656",
        "best_epoch": "12",
        "accuracy": "0.86",
        "macro_f1": "0.85",
        "benchmark_accuracy": "0.84",
        "benchmark_macro_f1": "0.83",
        "tn": "100",
        "fp": "10",
        "fn": "8",
        "tp": "120",
        "model_path": "/tmp/model.bin",
        "data_fingerprint": "prev_fp",
        "status": "TRAINED",
    }

    captured_rows: list[dict] = []

    monkeypatch.setattr(pipeline, "_read_history", lambda: [latest])
    monkeypatch.setattr(pipeline, "_append_history", lambda row: captured_rows.append(row))
    monkeypatch.setattr(pipeline, "_render_graphs", lambda: None)
    monkeypatch.setattr(pipeline, "_read_previous_fingerprint", lambda: "prev_fp")
    monkeypatch.setattr(pipeline, "_compute_data_fingerprint", lambda _: "next_fp")

    monkeypatch.setattr(
        pipeline,
        "build_wordfreq_dataset",
        lambda **_: {
            "english_count_written": 88900,
            "non_english_count_written": 110000,
            "english_output": "/tmp/english_words.txt",
            "non_english_output": "/tmp/non_english_words.txt",
        },
    )

    def _unexpected_build(*args, **kwargs):
        raise AssertionError("training build_dataset should not run when class-ratio drift gate triggers")

    monkeypatch.setattr(pipeline, "build_dataset", _unexpected_build)

    result = pipeline.run_pipeline(
        only_if_new_data=True,
        live_augment=False,
        max_class_ratio_drift=0.03,
    )

    assert result["status"] == "SKIPPED_CLASS_RATIO_DRIFT"
    assert result["decision"] == "DATA_DRIFT_GUARD"
    assert result["promotion_decision"] == "SKIPPED"
    assert "CLASS_RATIO_DRIFT" in str(result["promotion_reason"])
    assert captured_rows

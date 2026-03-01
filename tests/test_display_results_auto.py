import csv

from src.lang_detect import display_results, pipeline


def test_show_auto_prints_random_word(tmp_path, monkeypatch, capsys) -> None:
    history_path = tmp_path / "training_history.csv"

    row = {field: "" for field in pipeline.HISTORY_FIELDS}
    row.update(
        {
            "timestamp_utc": "2026-02-28T00:00:00+00:00",
            "english_words": "120",
            "non_english_words": "120",
            "dataset_rows": "240",
            "best_epoch": "1",
            "accuracy": "0.9000",
            "macro_f1": "0.8900",
            "delta_accuracy": "0.0000",
            "delta_macro_f1": "0.0000",
            "benchmark_accuracy": "0.8800",
            "benchmark_macro_f1": "0.8700",
            "delta_benchmark_accuracy": "0.0000",
            "delta_benchmark_macro_f1": "0.0000",
            "decision": "NO_IMPROVEMENT",
            "is_new_best": "0",
            "status": "TRAINED",
            "data_changed": "1",
            "live_sample_word": "hola",
            "live_sample_lang": "es",
            "tn": "10",
            "fp": "1",
            "fn": "1",
            "tp": "10",
            "data_fingerprint": "abc",
            "model_path": "/tmp/candidate.bin",
            "candidate_id": "fasttext_exploit",
            "model_family": "fasttext",
            "promotion_decision": "NOT_PROMOTED",
            "promotion_reason": "REJECTED_F1_DELTA_TOO_LOW",
            "promoted_model_path": "/tmp/champion.bin",
        }
    )

    with history_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=pipeline.HISTORY_FIELDS)
        writer.writeheader()
        writer.writerow(row)

    monkeypatch.setattr(display_results, "HISTORY_PATH", history_path)
    display_results.show_auto()

    output = capsys.readouterr().out
    assert "random_word : hola (es)" in output


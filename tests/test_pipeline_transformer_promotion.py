from pathlib import Path

from src.lang_detect import pipeline


def _fake_ds_meta(tmp_path: Path) -> dict:
    en = tmp_path / "english.txt"
    ne = tmp_path / "non_english.txt"
    en.write_text("hello\nbook\n", encoding="utf-8")
    ne.write_text("bonjour\nhola\n", encoding="utf-8")
    return {
        "english_output": str(en),
        "non_english_output": str(ne),
        "english_count_written": 2,
        "non_english_count_written": 2,
    }


def _common_monkeypatches(monkeypatch, tmp_path: Path) -> dict:
    captured = {"rows": [], "manifest": None}

    monkeypatch.setattr(pipeline, "_read_history", lambda: [])
    monkeypatch.setattr(pipeline, "_append_history", lambda row: captured["rows"].append(row))
    monkeypatch.setattr(pipeline, "_write_fingerprint", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_render_graphs", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_save_live_buffer", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_load_live_buffer", lambda *args, **kwargs: pipeline._default_live_buffer())
    monkeypatch.setattr(pipeline, "_read_previous_fingerprint", lambda *args, **kwargs: "old")
    monkeypatch.setattr(pipeline, "build_wordfreq_dataset", lambda *args, **kwargs: _fake_ds_meta(tmp_path))
    monkeypatch.setattr(pipeline, "build_dataset", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "ensure_benchmark", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "load_benchmark_words", lambda *args, **kwargs: set())
    monkeypatch.setattr(pipeline, "export_fasttext_data", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "_count_lines", lambda *args, **kwargs: 5)
    monkeypatch.setattr(pipeline.shutil, "copy2", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline.shutil, "copytree", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline.shutil, "rmtree", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "write_champion_manifest",
        lambda payload, *_args, **_kwargs: captured.__setitem__("manifest", payload),
    )

    monkeypatch.setattr(
        pipeline,
        "train_fasttext",
        lambda **kwargs: {
            "candidate_id": kwargs["candidate_id"],
            "model_family": "fasttext",
            "model_path": str(tmp_path / f"{kwargs['candidate_id']}.bin"),
            "best_epoch": 1,
            "accuracy": 0.80,
            "macro_f1": 0.79,
            "tn": 10,
            "fp": 2,
            "fn": 2,
            "tp": 10,
            "params": {},
        },
    )
    monkeypatch.setattr(
        pipeline,
        "evaluate_fasttext_model",
        lambda *args, **kwargs: {"accuracy": 0.80, "macro_f1": 0.79, "tn": 10, "fp": 2, "fn": 2, "tp": 10},
    )
    monkeypatch.setattr(
        pipeline,
        "train_transformer",
        lambda **kwargs: {
            "candidate_id": "transformer_xlmr",
            "model_family": "transformer",
            "runtime": "pytorch_transformer",
            "checkpoint_path": str(tmp_path / "checkpoint"),
            "model_path": str(tmp_path / "checkpoint"),
            "calibration_path": str(tmp_path / "calibration.json"),
            "params": {},
            "best_epoch": 1,
            "accuracy": 0.90,
            "macro_f1": 0.89,
            "tn": 15,
            "fp": 1,
            "fn": 1,
            "tp": 15,
            "benchmark_accuracy": 0.91,
            "benchmark_macro_f1": 0.90,
            "threshold": 0.5,
            "temperature": 1.0,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "export_transformer_to_onnx",
        lambda **kwargs: {
            "onnx_model_path": str(tmp_path / "model.onnx"),
            "int8_model_path": str(tmp_path / "model.int8.onnx"),
        },
    )
    monkeypatch.setattr(
        pipeline,
        "evaluate_transformer_model",
        lambda *args, **kwargs: {"accuracy": 0.91, "macro_f1": 0.90, "tn": 16, "fp": 0, "fn": 1, "tp": 15},
    )
    return captured


def test_pipeline_promotes_transformer_when_better(monkeypatch, tmp_path: Path) -> None:
    captured = _common_monkeypatches(monkeypatch, tmp_path)
    monkeypatch.setattr(
        pipeline,
        "load_champion_manifest",
        lambda *_args, **_kwargs: {
            "active": {"model_family": "fasttext", "model_path": "/tmp/champion.bin"},
            "benchmark": {"accuracy": 0.88, "macro_f1": 0.87},
        },
    )

    result = pipeline.run_pipeline(
        only_if_new_data=False,
        live_augment=False,
        enable_transformer=True,
        use_ensemble=False,
    )

    assert result["promotion_decision"] == "PROMOTED"
    assert result["model_family"] == "transformer"
    assert captured["manifest"] is not None
    assert captured["manifest"]["active"]["model_family"] == "transformer"


def test_pipeline_rejects_transformer_when_delta_too_small(monkeypatch, tmp_path: Path) -> None:
    captured = _common_monkeypatches(monkeypatch, tmp_path)
    monkeypatch.setattr(
        pipeline,
        "load_champion_manifest",
        lambda *_args, **_kwargs: {
            "active": {"model_family": "fasttext", "model_path": "/tmp/champion.bin"},
            "benchmark": {"accuracy": 0.91, "macro_f1": 0.899},
        },
    )

    result = pipeline.run_pipeline(
        only_if_new_data=False,
        live_augment=False,
        enable_transformer=True,
        use_ensemble=False,
    )

    assert result["promotion_decision"] == "NOT_PROMOTED"
    assert result["promotion_reason"] == "REJECTED_F1_DELTA_TOO_LOW"
    assert captured["manifest"] is None

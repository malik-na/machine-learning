import csv
import os
from pathlib import Path

import pytest

from src.lang_detect.export_onnx import export_transformer_to_onnx
from src.lang_detect.predict_transformer import predict_probabilities_transformer, predict_word_transformer
from src.lang_detect.train_transformer import train_transformer


def _write_dataset(path: Path, per_class: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "label"])
        for idx in range(per_class):
            writer.writerow([f"hello{idx}", 1])
            writer.writerow([f"bonjour{idx}", 0])


def _write_benchmark(path: Path, rows: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "label"])
        for idx in range(rows):
            writer.writerow([f"hello_b{idx}", 1])
            writer.writerow([f"bonjour_b{idx}", 0])


@pytest.fixture()
def transformer_training_artifacts(tmp_path: Path):
    backbone = os.environ.get("TRANSFORMER_TEST_BACKBONE")
    if not backbone:
        pytest.skip("Set TRANSFORMER_TEST_BACKBONE to run transformer integration tests")

    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")

    dataset = tmp_path / "words.csv"
    benchmark = tmp_path / "benchmark.csv"
    hard_neg = tmp_path / "hard_negatives.txt"
    output_dir = tmp_path / "transformer"

    _write_dataset(dataset)
    _write_benchmark(benchmark)
    hard_neg.write_text("bonjour\nhola\nciao\n", encoding="utf-8")

    result = train_transformer(
        output_dir=output_dir,
        dataset_path=dataset,
        benchmark_path=benchmark,
        hard_negative_path=hard_neg,
        backbone=backbone,
        max_len=16,
        epochs=1,
        seeds=(13,),
    )
    return result


def test_train_transformer_tiny_end_to_end(transformer_training_artifacts) -> None:
    result = transformer_training_artifacts
    label, probability = predict_word_transformer(
        word="hello123",
        model_path=Path(str(result["checkpoint_path"])),
        runtime="pytorch",
    )
    assert label in (0, 1)
    assert 0.0 <= probability <= 1.0


def test_export_onnx_parity(transformer_training_artifacts, tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    result = transformer_training_artifacts
    checkpoint = Path(str(result["checkpoint_path"]))
    onnx_path = tmp_path / "model.onnx"
    int8_path = tmp_path / "model.int8.onnx"

    export_info = export_transformer_to_onnx(
        checkpoint_dir=checkpoint,
        onnx_out=onnx_path,
        int8_out=int8_path,
        max_len=16,
    )
    model_path = Path(export_info["int8_model_path"] or export_info["onnx_model_path"])

    words = ["hello999", "bonjour999", "hola999"]
    pytorch_probs = predict_probabilities_transformer(words, model_path=checkpoint, runtime="pytorch", max_len=16)
    onnx_probs = predict_probabilities_transformer(words, model_path=model_path, runtime="onnx", max_len=16)
    for left, right in zip(pytorch_probs, onnx_probs):
        assert abs(left - right) < 0.15

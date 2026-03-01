import argparse
from pathlib import Path

from .config import (
    TRANSFORMER_CHECKPOINT_DIR,
    TRANSFORMER_MODEL_INT8_ONNX_PATH,
    TRANSFORMER_MODEL_ONNX_PATH,
)


def _require_module(name: str):
    import importlib

    return importlib.import_module(name)


def export_transformer_to_onnx(
    checkpoint_dir: Path = TRANSFORMER_CHECKPOINT_DIR,
    onnx_out: Path = TRANSFORMER_MODEL_ONNX_PATH,
    int8_out: Path = TRANSFORMER_MODEL_INT8_ONNX_PATH,
    max_len: int = 24,
) -> dict[str, str]:
    torch = _require_module("torch")
    transformers = _require_module("transformers")

    checkpoint_dir = checkpoint_dir.resolve()
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint_dir)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.eval()

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner_model):
            super().__init__()
            self.inner_model = inner_model

        def forward(self, input_ids, attention_mask):
            return self.inner_model(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = _Wrapper(model)
    dummy = tokenizer(
        ["hello"],
        truncation=True,
        max_length=max_len,
        padding="max_length",
        return_tensors="pt",
    )

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(onnx_out),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=17,
    )

    quantized_path = ""
    try:
        ort_quant = _require_module("onnxruntime.quantization")
        ort_quant.quantize_dynamic(
            model_input=str(onnx_out),
            model_output=str(int8_out),
            weight_type=ort_quant.QuantType.QInt8,
        )
        quantized_path = str(int8_out)
    except Exception:
        # Keep unquantized ONNX output if quantization backend is unavailable.
        quantized_path = ""

    return {
        "onnx_model_path": str(onnx_out),
        "int8_model_path": quantized_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export transformer checkpoint to ONNX (and optional INT8)")
    parser.add_argument("--checkpoint", type=Path, default=TRANSFORMER_CHECKPOINT_DIR)
    parser.add_argument("--onnx-out", type=Path, default=TRANSFORMER_MODEL_ONNX_PATH)
    parser.add_argument("--int8-out", type=Path, default=TRANSFORMER_MODEL_INT8_ONNX_PATH)
    parser.add_argument("--max-len", type=int, default=24)
    args = parser.parse_args()

    result = export_transformer_to_onnx(
        checkpoint_dir=args.checkpoint,
        onnx_out=args.onnx_out,
        int8_out=args.int8_out,
        max_len=args.max_len,
    )
    print(f"ONNX model: {result['onnx_model_path']}")
    if result["int8_model_path"]:
        print(f"INT8 ONNX model: {result['int8_model_path']}")
    else:
        print("INT8 ONNX quantization unavailable; only FP ONNX model was exported")


if __name__ == "__main__":
    main()

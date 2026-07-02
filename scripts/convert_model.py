#!/usr/bin/env python3
import argparse
import importlib.metadata
import json
import shutil
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import torch
import coremltools as ct
from coremltools.optimize.coreml import (
    OptimizationConfig,
    OpLinearQuantizerConfig,
    linear_quantize_weights,
)
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
SEQ_LEN = 512
VOCAB_DEST = Path("Sources/LLMLingua/Resources/vocab.txt")


# torch.jit.trace requires a plain tensor return; BertForTokenClassification returns a dataclass
class _Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def _convert(model: torch.nn.Module) -> ct.models.MLModel:
    wrapper = _Wrapper(model)
    dummy = torch.ones(1, SEQ_LEN, dtype=torch.long)
    traced = torch.jit.trace(wrapper, (dummy, dummy))
    return ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, SEQ_LEN), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(1, SEQ_LEN), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="logits")],
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS16,
    )


def _quantize(mlmodel: ct.models.MLModel, quantization: str) -> ct.models.MLModel:
    print(f"Quantizing ({quantization})...")
    if quantization == "int8":
        dtype = np.int8
    elif quantization == "int4":
        if not hasattr(np, "int4"):
            raise SystemExit("INT4 requires numpy>=2.0 and coremltools>=8.0")
        dtype = np.int4  # type: ignore[attr-defined]
    else:
        raise ValueError(f"unknown quantization: {quantization!r}")

    config = OptimizationConfig(
        global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype=dtype)
    )
    return linear_quantize_weights(mlmodel, config=config)


def _verify(model: torch.nn.Module, mlmodel: ct.models.MLModel, atol: float) -> dict:
    print(f"Verifying (atol={atol})...")
    ids = np.zeros((1, SEQ_LEN), dtype=np.int32)
    mask = np.zeros((1, SEQ_LEN), dtype=np.int32)
    ids[0, 0] = 101       # [CLS]
    ids[0, 1:50] = 2      # filler token IDs
    ids[0, 50] = 102      # [SEP]
    mask[0, :51] = 1

    with torch.no_grad():
        pt_logits = model(
            input_ids=torch.from_numpy(ids.astype(np.int64)),
            attention_mask=torch.from_numpy(mask.astype(np.int64)),
        ).logits.numpy()

    # Save to a temp package and reload CPU_ONLY to avoid Metal/MLIR JIT compilation crashes
    with tempfile.TemporaryDirectory() as tmp:
        tmp_pkg = Path(tmp) / "verify.mlpackage"
        mlmodel.save(str(tmp_pkg))
        cpu_model = ct.models.MLModel(str(tmp_pkg), compute_units=ct.ComputeUnit.CPU_ONLY)

    coreml_logits = cpu_model.predict({"input_ids": ids, "attention_mask": mask})["logits"]

    max_diff = float(np.max(np.abs(pt_logits - coreml_logits)))
    passed = max_diff <= atol
    print(f"  max logit diff: {max_diff:.6f} [{'PASS' if passed else 'FAIL'}]")
    if not passed:
        raise RuntimeError(
            f"verification failed: max diff {max_diff:.6f} exceeds atol {atol}"
        )
    return {"max_logit_diff": max_diff, "atol": atol, "passed": passed}


def main() -> None:
    default_atol = {"none": 1e-3, "int8": 0.5, "int4": 1.0}

    parser = argparse.ArgumentParser(description="Convert LLMLingua-2 BERT model to CoreML")
    parser.add_argument(
        "--quantization", choices=["int8", "int4", "none"], default="int8"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("Model"),
        help="directory for .mlpackage and model_info.json (default: Model/)",
    )
    parser.add_argument(
        "--atol", type=float, default=None,
        help=(
            "logit verification tolerance "
            f"(defaults: none={default_atol['none']}, int8={default_atol['int8']}, int4={default_atol['int4']})"
        ),
    )
    args = parser.parse_args()

    atol = args.atol if args.atol is not None else default_atol[args.quantization]
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {MODEL_NAME}...")
    # attn_implementation="eager" avoids SDPA ops that coremltools cannot convert
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME, attn_implementation="eager"
    )
    model.eval()

    print("Converting to CoreML...")
    mlmodel = _convert(model)

    if args.quantization != "none":
        mlmodel = _quantize(mlmodel, args.quantization)

    verification = _verify(model, mlmodel, atol)

    pkg_path = args.output / "llmlingua2.mlpackage"
    print(f"Saving {pkg_path}...")
    mlmodel.save(str(pkg_path))

    print(f"Copying vocab.txt → {VOCAB_DEST}")
    VOCAB_DEST.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.save_pretrained(tmp)
        shutil.copy(Path(tmp) / "vocab.txt", VOCAB_DEST)

    info = {
        "model_name": MODEL_NAME,
        "quantization": args.quantization,
        "coremltools_version": importlib.metadata.version("coremltools"),
        "transformers_version": importlib.metadata.version("transformers"),
        "torch_version": torch.__version__,
        "date": date.today().isoformat(),
        "mlpackage": str(pkg_path),
        "vocab": str(VOCAB_DEST),
        "verification": verification,
    }
    info_path = args.output / "model_info.json"
    info_path.write_text(json.dumps(info, indent=2))

    print(f"Saved model_info.json → {info_path}")
    print()
    print("Next: add vocab.txt to Package.swift resources for the LLMLingua target:")
    print('  resources: [.copy("Resources/vocab.txt")]')


if __name__ == "__main__":
    main()

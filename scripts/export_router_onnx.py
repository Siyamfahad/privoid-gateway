#!/usr/bin/env python3
"""Optional utility to export Privoid-Router-34M (`model.safetensors`) to ONNX with parity check.

Usage:
  uv run --with torch --with onnx --with onnxruntime python scripts/export_router_onnx.py \
      --model-dir ./models/Privoid-Router-34M
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


def load_privoid_module(py_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("privoid_model", py_path)
    if spec is None or spec.loader is None:
        msg = f"Unable to load module spec from {py_path}"
        raise RuntimeError(msg)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def export_and_verify(model_dir: Path, output_path: Path, tol: float = 1e-4) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    privoid_mod = load_privoid_module(model_dir / "privoid_model.py")
    model = privoid_mod.PrivoidRouter(cfg, dropout=0.0)
    model.load_state_dict(load_file(str(model_dir / "model.safetensors")))
    model.eval()

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    sample_ids = [
        2,
        *tokenizer.encode("Design a distributed consensus protocol.", add_special_tokens=False).ids[
            :63
        ],
    ]
    ids_tensor = torch.tensor([sample_ids], dtype=torch.long)
    mask_tensor = ids_tensor != 0

    torch.onnx.export(
        model,
        (ids_tensor, mask_tensor),
        str(output_path),
        input_names=["input_ids", "pad_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq_len"},
            "pad_mask": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    with torch.no_grad():
        pt_logit = float(model(ids_tensor, mask_tensor).item())

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(
        None,
        {
            "input_ids": np.asarray([sample_ids], dtype=np.int64),
            "pad_mask": np.asarray([[tid != 0 for tid in sample_ids]], dtype=bool),
        },
    )[0]
    onnx_logit = float(ort_out[0])
    diff = abs(pt_logit - onnx_logit)
    if diff > tol:
        msg = f"Numerical parity failed: |{pt_logit} - {onnx_logit}| = {diff} > {tol}"
        raise AssertionError(msg)
    print(f"Exported {output_path} successfully (max logit diff = {diff:.2e} <= {tol:.1e})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Privoid-Router-34M to ONNX")
    parser.add_argument("--model-dir", type=Path, default=Path("models/Privoid-Router-34M"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out = args.output or (args.model_dir / "model.onnx")
    export_and_verify(args.model_dir, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

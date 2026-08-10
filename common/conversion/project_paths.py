from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMON_ROOT = PROJECT_ROOT / "common"
WEIGHTS_DIR = COMMON_ROOT / "weights"
VENDOR_DIR = COMMON_ROOT / "vendor"
SAM3_SOURCE = VENDOR_DIR / "sam3-main"
TENSORRT_REFERENCE = VENDOR_DIR / "SAM3-TENSORRT-PYTHON-main"
TEST_DATA_DIR = COMMON_ROOT / "test_data"
ARTIFACTS_DIR = COMMON_ROOT / ".artifacts"
ONNX_DIR = ARTIFACTS_DIR / "onnx"
PYTORCH_DIR = ARTIFACTS_DIR / "pytorch"

OFFICIAL_WEIGHT = WEIGHTS_DIR / "sam3.pt"
TRAINING_CHECKPOINT = WEIGHTS_DIR / "checkpoints_5.pt"
PRODUCTION_WEIGHT = WEIGHTS_DIR / "sam3_gold_wire_r5_model_fp32.pt"
TOKENIZER_JSON = TENSORRT_REFERENCE / "Onnx-Models" / "tokenizer.json"


def add_sam3_source() -> None:
    source = str(SAM3_SOURCE)
    if source not in sys.path:
        sys.path.insert(0, source)


def tensorrt_root() -> Path:
    value = os.environ.get("SAM3_TRT_ROOT", "").strip()
    if not value:
        raise RuntimeError(
            "SAM3_TRT_ROOT is not set. Point it to TensorRT-10.16.1.11, "
            "for example: $env:SAM3_TRT_ROOT='D:\\deps\\TensorRT-10.16.1.11'"
        )
    root = Path(value).expanduser().resolve()
    if not (root / "bin" / "trtexec.exe").is_file():
        raise RuntimeError(f"TensorRT 10.16.1.11 trtexec.exe was not found under {root}")
    return root

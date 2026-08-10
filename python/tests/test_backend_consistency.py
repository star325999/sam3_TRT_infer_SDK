import cv2
import numpy as np
from pathlib import Path


def test_tensorrt_matches_onnx(model, images):
    root = Path(__file__).resolve().parents[2]
    _, image = images[0]
    trt = model.predict(image, "gold wire") != 0
    onnx_path = root / "common" / ".artifacts" / "onnx" / "onnx_mask.png"
    onnx_image = cv2.imread(str(onnx_path), 0)
    assert onnx_image is not None, f"run common/conversion/validate_onnx.py first: {onnx_path}"
    onnx = onnx_image != 0
    assert np.logical_and(trt, onnx).sum() / np.logical_or(trt, onnx).sum() >= 0.90

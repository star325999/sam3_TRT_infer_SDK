import cv2
import numpy as np
from pathlib import Path


def test_tensorrt_matches_onnx(model, images):
    root = Path(__file__).resolve().parents[1]
    _, image = images[0]
    trt = model.predict(image, "gold wire") != 0
    onnx = cv2.imread(str(root / "outputs" / "onnx" / "onnx_mask.png"), 0) != 0
    assert np.logical_and(trt, onnx).sum() / np.logical_or(trt, onnx).sum() >= 0.90

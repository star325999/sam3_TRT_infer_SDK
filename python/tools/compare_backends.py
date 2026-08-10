import json
import sys
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PYTHON_ROOT.parent
COMMON_ARTIFACTS = PROJECT_ROOT / "common" / ".artifacts"
sys.path.insert(0, str(PYTHON_ROOT / "src"))

import cv2
import numpy as np

from sam3_sdk import SAM3

IMAGE_PATH = PROJECT_ROOT / "common" / "test_data" / "3_2d.jpg"
OUT = PYTHON_ROOT / ".artifacts" / "comparisons"


def mask_metrics(a, b):
    aa, bb = a != 0, b != 0
    union = np.logical_or(aa, bb).sum()
    difference = np.abs(aa.astype(np.float32) - bb.astype(np.float32))
    return {"iou": float(np.logical_and(aa, bb).sum() / union if union else 1.0),
            "foreground_a": int(aa.sum()), "foreground_b": int(bb.sum()),
            "max_abs": float(difference.max()), "mean_abs": float(difference.mean())}


def overlay(image, mask):
    result = image.copy()
    selected = mask != 0
    result[selected] = (result[selected].astype(np.float32) * 0.55 + np.array([0, 0, 255]) * 0.45).astype(np.uint8)
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(IMAGE_PATH))
    pytorch_mask = cv2.imread(str(COMMON_ARTIFACTS / "pytorch" / "mask.png"), 0)
    onnx_mask = cv2.imread(str(COMMON_ARTIFACTS / "onnx" / "onnx_mask.png"), 0)
    model = SAM3()
    trt_result = model.predict_instances(image, "gold wire")
    masks = {"pytorch": pytorch_mask, "onnx": onnx_mask, "tensorrt": trt_result.union_mask}
    for name, mask in masks.items():
        cv2.imwrite(str(OUT / f"{name}_mask.png"), mask)
        cv2.imwrite(str(OUT / f"{name}_overlay.jpg"), overlay(image, mask))
    pytorch_metrics = json.loads((COMMON_ARTIFACTS / "pytorch" / "metrics.json").read_text())
    onnx_metrics = json.loads((COMMON_ARTIFACTS / "onnx" / "validation_metrics.json").read_text())
    metrics = {
        "pytorch_vs_onnx": mask_metrics(pytorch_mask, onnx_mask),
        "pytorch_vs_tensorrt": mask_metrics(pytorch_mask, trt_result.union_mask),
        "onnx_vs_tensorrt": mask_metrics(onnx_mask, trt_result.union_mask),
        "export_graph_pytorch_vs_onnx_iou": onnx_metrics["end_to_end"]["export_graph_pytorch_iou"],
        "timings_seconds": {"pytorch": pytorch_metrics.get("total_seconds"),
                            "onnx": onnx_metrics["end_to_end"]["seconds"],
                            "tensorrt": model.last_timings},
        "tensorrt_scores": trt_result.scores.tolist(), "finite": True,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

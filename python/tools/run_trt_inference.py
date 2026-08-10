import json
import sys
import time
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PYTHON_ROOT.parent
sys.path.insert(0, str(PYTHON_ROOT / "src"))

import cv2
import cupy as cp
import numpy as np

from sam3_sdk import SAM3

IMAGE_PATH = PROJECT_ROOT / "common" / "test_data" / "3_2d.jpg"
OUTPUT_DIR = PYTHON_ROOT / ".artifacts" / "tensorrt"
PROMPT = "gold wire"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise RuntimeError(f"could not read {IMAGE_PATH}")
    started = time.perf_counter()
    model = SAM3()
    initialization = time.perf_counter() - started
    model.predict(image, PROMPT)  # warmup
    free_before, total = cp.cuda.runtime.memGetInfo()
    result = model.predict_instances(image, PROMPT)
    free_after, _ = cp.cuda.runtime.memGetInfo()
    cv2.imwrite(str(OUTPUT_DIR / "mask.png"), result.union_mask)
    overlay = image.copy()
    overlay[result.union_mask != 0] = (0.55 * overlay[result.union_mask != 0] + 0.45 * np.array([0, 0, 255])).astype("uint8")
    cv2.imwrite(str(OUTPUT_DIR / "overlay.jpg"), overlay)
    metrics = {
        "image": str(IMAGE_PATH), "prompt": PROMPT, "initialization_seconds": initialization,
        "timings": model.last_timings, "count": result.count, "scores": result.scores.tolist(),
        "foreground_pixels": int((result.union_mask != 0).sum()),
        "gpu_memory_used_after_warmup_bytes": int(total - free_before),
        "gpu_memory_change_bytes": int(free_before - free_after),
        "engine_execution_counts": [model.vision.execution_count, model.text.execution_count, model.decoder.execution_count],
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

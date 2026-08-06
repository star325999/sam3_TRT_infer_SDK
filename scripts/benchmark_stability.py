import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PATH"] = str(ROOT / "TensorRT-10.16.1.11" / "bin") + os.pathsep + os.environ.get("PATH", "")

import cv2
import cupy as cp
import numpy as np
from sam3_sdk import SAM3

IMAGE_PATHS = sorted((ROOT / "test_imgs").glob("*"))[:3]
PROMPTS = ("gold wire", "gold wire", "person")
ITERATIONS = 10


def percentile(values, q):
    return float(np.percentile(np.asarray(values), q))


def main():
    model = SAM3()
    records = []
    for index in range(ITERATIONS):
        path = IMAGE_PATHS[index % len(IMAGE_PATHS)]
        image = cv2.imread(str(path))
        prompt = PROMPTS[index % len(PROMPTS)]
        started = time.perf_counter()
        result = model.predict_instances(image, prompt)
        elapsed = time.perf_counter() - started
        free, total = cp.cuda.runtime.memGetInfo()
        records.append({"iteration": index + 1, "image": path.name, "shape": list(image.shape),
                        "prompt": prompt, "count": result.count, "seconds": elapsed,
                        "timings": model.last_timings, "gpu_used_bytes": int(total - free)})
    elapsed_values = [item["seconds"] for item in records]
    latter_memory = [item["gpu_used_bytes"] for item in records[5:]]
    report = {"iterations": records, "first_seconds": elapsed_values[0],
              "warm_average_seconds": statistics.mean(elapsed_values[1:]),
              "p50_seconds": percentile(elapsed_values[1:], 50), "p95_seconds": percentile(elapsed_values[1:], 95),
              "peak_gpu_used_bytes": max(item["gpu_used_bytes"] for item in records),
              "latter_half_gpu_range_bytes": max(latter_memory) - min(latter_memory),
              "engine_execution_counts": [model.vision.execution_count, model.text.execution_count, model.decoder.execution_count],
              "prompt_cache_entries": len(model._prompt_cache)}
    path = ROOT / "outputs" / "tensorrt" / "stability_metrics.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "iterations"}, indent=2))


if __name__ == "__main__":
    main()

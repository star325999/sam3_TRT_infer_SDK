from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import cv2


def validate(result, shape: tuple[int, int]) -> None:
    assert result.mask.shape == shape and result.mask.dtype == np.uint8
    assert np.any(result.mask)
    assert all(item.id == index for index, item in enumerate(result.instances, 1))
    assert all(result.instances[index].score >= result.instances[index + 1].score
               for index in range(len(result.instances) - 1))
    height, width = shape
    for instance in result.instances:
        x1, y1, x2, y2 = instance.box
        assert 0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height
        for contour in instance.contours:
            assert contour.dtype == np.int32 and contour.ndim == 2 and contour.shape[1] == 2
            assert np.all((0 <= contour[:, 0]) & (contour[:, 0] < width))
            assert np.all((0 <= contour[:, 1]) & (contour[:, 1] < height))


def signature(result) -> str:
    digest = hashlib.sha256(result.mask)
    for instance in result.instances:
        digest.update(np.asarray([instance.id], np.uint32).tobytes())
        digest.update(np.asarray([instance.score], np.float32).tobytes())
        digest.update(instance.box.astype(np.float32, copy=False).tobytes())
        for contour in instance.contours:
            digest.update(contour.astype(np.int32, copy=False).tobytes())
    return digest.hexdigest()


def timed_predict(model, image, tile_size=None, overlap=0.1):
    started = time.perf_counter()
    result = model.predict(image, "gold wire", tile_size, overlap)
    return result, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path.insert(0, str(package))
    from sam3_native import SAM3

    before_logs = set((package / "logs").glob("sam3_worker_*.log"))
    records = []
    model = SAM3(package, timeout_seconds=1200)
    try:
        tiled_results = {}
        for name in ("3_2d", "41_0"):
            image = cv2.imread(str(package / "data" / f"{name}.jpg"), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"could not decode {name}.jpg")
            direct, direct_seconds = timed_predict(model, image)
            validate(direct, image.shape[:2])
            tiled, tiled_seconds = timed_predict(model, image, 1024, 0.1)
            validate(tiled, image.shape[:2])
            tiled_results[name] = signature(tiled)
            records.append({
                "image": f"{name}.jpg",
                "direct_seconds": direct_seconds,
                "direct_instances": len(direct.instances),
                "tiled_seconds": tiled_seconds,
                "tiled_instances": len(tiled.instances),
                "tiled_foreground_pixels": int(np.count_nonzero(tiled.mask)),
                "tiled_signature": tiled_results[name],
            })

        repeated_image = cv2.imread(str(package / "data" / "41_0.jpg"), cv2.IMREAD_COLOR)
        if repeated_image is None:
            raise RuntimeError("could not decode 41_0.jpg")
        repeated, repeated_seconds = timed_predict(model, repeated_image, 1024, 0.1)
        validate(repeated, repeated_image.shape[:2])
        deterministic_full_image = signature(repeated) == tiled_results["41_0"]
        assert deterministic_full_image

        sample = repeated_image[:512, :512]
        stability_signatures = []
        stability_seconds = []
        for _ in range(10):
            result, elapsed = timed_predict(model, sample, 256, 0.1)
            validate(result, sample.shape[:2])
            stability_signatures.append(signature(result)); stability_seconds.append(elapsed)
        deterministic_stability = len(set(stability_signatures)) == 1
        assert deterministic_stability
    finally:
        model.close()

    new_logs = set((package / "logs").glob("sam3_worker_*.log")) - before_logs
    worker_log = max(new_logs, key=lambda item: item.stat().st_mtime)
    log = worker_log.read_text(encoding="utf-8")
    predictions = re.findall(r"text_cache_hit=(\d+).*?device_used_bytes=(\d+)", log)
    assert len(predictions) >= 90
    last_ninety = predictions[-90:]
    text_cache_hot = all(int(hit) == 1 for hit, _ in last_ninety)
    last_five_memory_stable = len({int(memory) for _, memory in last_ninety[-5:]}) == 1
    assert text_cache_hot and last_five_memory_stable
    report = {
        "status": "PASS",
        "tile_size": 1024,
        "overlap": 0.1,
        "images": records,
        "41_0_second_tiled_seconds": repeated_seconds,
        "41_0_tiled_deterministic": deterministic_full_image,
        "ten_small_tiled_runs_deterministic": deterministic_stability,
        "ten_small_tiled_average_seconds": sum(stability_seconds) / len(stability_seconds),
        "text_cache_hot_for_last_90_tiles": text_cache_hot,
        "last_five_tiles_no_device_memory_growth": last_five_memory_stable,
        "worker_log": str(worker_log.relative_to(package)),
    }
    reports = package / "reports"; reports.mkdir(exist_ok=True)
    output = reports / "tiled_acceptance_runtime.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for record in records:
        print(f"{record['image']} 普通与滑窗推理测试完毕")
    print("滑窗确定性、文本缓存和显存稳定性测试完毕")
    print("SAM3 滑窗部署验收完毕")
    print(f"详细报告：{output.relative_to(package)}")


if __name__ == "__main__":
    main()

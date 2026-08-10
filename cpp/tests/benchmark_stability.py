from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Ten-run native Worker stability benchmark")
    parser.add_argument("package", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path.insert(0, str(package))
    from sam3_native import SAM3

    image = cv2.imread(str(package / "data" / "41_0.jpg"), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("could not read 41_0.jpg")
    before_logs = set((package / "logs").glob("sam3_worker_*.log"))
    times = []
    digests = []
    with SAM3(package, timeout_seconds=300) as model:
        for _ in range(10):
            started = time.perf_counter()
            result = model.predict(image, "gold wire")
            times.append(time.perf_counter() - started)
            digests.append(hashlib.sha256(result.mask).hexdigest())
            assert len(result.instances) == 13
    new_logs = set((package / "logs").glob("sam3_worker_*.log")) - before_logs
    log_path = max(new_logs, key=lambda item: item.stat().st_mtime)
    log = log_path.read_text(encoding="utf-8")
    initialization = re.search(
        r"shared_context_bytes=(\d+) persistent_device_bytes=(\d+) .*?"
        r"device_used_before_bytes=(\d+) device_used_after_init_bytes=(\d+) sdk_device_delta_bytes=(\d+)", log)
    predictions = re.findall(
        r"instances=(\d+) text_cache_hit=(\d+) total_seconds=([0-9.]+) "
        r"device_used_bytes=(\d+) sdk_device_delta_bytes=(\d+)", log)
    if initialization is None or len(predictions) < 10:
        raise AssertionError(f"incomplete Worker log: {log_path}")
    user_predictions = predictions[-10:]
    memory = [int(item[3]) for item in user_predictions]
    assert len(set(memory[-5:])) == 1, memory
    assert all(int(item[1]) == 1 for item in user_predictions[1:]), user_predictions
    assert len(set(digests)) == 1
    report = {
        "image": "41_0.jpg",
        "runs": 10,
        "all_masks_identical": True,
        "second_same_prompt_text_cache_hit": bool(int(user_predictions[1][1])),
        "last_five_device_used_bytes": memory[-5:],
        "last_five_no_growth": True,
        "client_seconds": times,
        "last_five_client_average_seconds": sum(times[-5:]) / 5,
        "shared_context_bytes": int(initialization.group(1)),
        "persistent_device_bytes_including_shared": int(initialization.group(2)),
        "device_used_before_bytes": int(initialization.group(3)),
        "device_used_after_init_bytes": int(initialization.group(4)),
        "sdk_device_delta_bytes": int(initialization.group(5)),
        "worker_log": str(log_path.relative_to(package)),
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    print(serialized)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

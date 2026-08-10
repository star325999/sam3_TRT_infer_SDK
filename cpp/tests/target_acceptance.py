from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import cv2


def mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    left = left != 0; right = right != 0
    union = np.logical_or(left, right).sum(dtype=np.int64)
    return 1.0 if union == 0 else float(np.logical_and(left, right).sum(dtype=np.int64) / union)


def box_iou_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return pairwise IoU for absolute xyxy boxes."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left_wh = np.maximum(left[:, 2:] - left[:, :2], 0.0)
    right_wh = np.maximum(right[:, 2:] - right[:, :2], 0.0)
    left_area = left_wh[:, 0] * left_wh[:, 1]
    right_area = right_wh[:, 0] * right_wh[:, 1]
    top_left = np.maximum(left[:, None, :2], right[None, :, :2])
    bottom_right = np.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection_wh = np.maximum(bottom_right - top_left, 0.0)
    intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
    union = left_area[:, None] + right_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)


def minimum_cost_assignment(cost: np.ndarray) -> np.ndarray:
    """Pure-NumPy Hungarian assignment; returns the selected column for each row."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"assignment cost must be square, got {cost.shape}")
    count = cost.shape[0]
    row_potential = np.zeros(count + 1, dtype=np.float64)
    column_potential = np.zeros(count + 1, dtype=np.float64)
    column_row = np.zeros(count + 1, dtype=np.int64)
    previous_column = np.zeros(count + 1, dtype=np.int64)
    for row in range(1, count + 1):
        column_row[0] = row
        minimum = np.full(count + 1, np.inf, dtype=np.float64)
        used = np.zeros(count + 1, dtype=bool)
        column = 0
        while True:
            used[column] = True
            current_row = column_row[column]
            delta = np.inf
            next_column = 0
            for candidate in range(1, count + 1):
                if used[candidate]:
                    continue
                reduced = cost[current_row - 1, candidate - 1] - row_potential[current_row] - column_potential[candidate]
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    previous_column[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(count + 1):
                if used[candidate]:
                    row_potential[column_row[candidate]] += delta
                    column_potential[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if column_row[column] == 0:
                break
        while True:
            previous = previous_column[column]
            column_row[column] = column_row[previous]
            column = previous
            if column == 0:
                break
    assignment = np.empty(count, dtype=np.int64)
    for column in range(1, count + 1):
        assignment[column_row[column] - 1] = column - 1
    return assignment


def match_instances(boxes: np.ndarray, golden_boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match rebuilt-engine queries to Golden instances instead of assuming score ranks are stable."""
    if boxes.shape != golden_boxes.shape:
        raise ValueError(f"box shapes differ: {boxes.shape} versus {golden_boxes.shape}")
    iou = box_iou_matrix(boxes, golden_boxes)
    assignment = minimum_cost_assignment(1.0 - iou)
    return assignment, iou[np.arange(len(boxes)), assignment]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-bundled-development-engines", action="store_true",
                        help="local SM 12.0 test only; release target must never use this option")
    parser.add_argument("--strict-reference", action="store_true",
                        help="require score <= 1e-3 and absolute box delta <= 1 px; use only with a same-engine reference")
    parser.add_argument("--verbose", action="store_true", help="print the complete JSON report")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from sam3_native import SAM3

    images = {name: cv2.imread(str(root / "data" / f"{name}.jpg"), cv2.IMREAD_COLOR)
              for name in ("3_2d", "41_0")}
    if any(image is None for image in images.values()):
        raise RuntimeError("could not decode packaged acceptance images")
    golden = np.load(root / "data" / "acceptance_golden.npz")
    expected_counts = {"3_2d": 60, "41_0": 13}
    before_logs = set((root / "logs").glob("sam3_worker_*.log"))
    started = time.perf_counter()
    model = SAM3(root)
    first_initialization_seconds = time.perf_counter() - started
    records = []
    run_seconds = []
    digests = []
    failures = []
    precision_notes = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    try:
        for name, image in images.items():
            begin = time.perf_counter(); result = model.predict(image, "gold wire")
            elapsed = time.perf_counter() - begin
            scores = np.asarray([item.score for item in result.instances], np.float32)
            boxes = np.asarray([item.box for item in result.instances], np.float32)
            golden_scores = golden[f"{name}_scores"]
            golden_boxes = golden[f"{name}_boxes"]
            record = {
                "image": f"{name}.jpg", "instances": len(result.instances), "client_seconds": elapsed,
                "union_mask_iou": mask_iou(result.mask, golden[f"{name}_mask"]),
                "matching_strategy": "maximum-total-box-IoU (Hungarian)",
            }
            if boxes.shape == golden_boxes.shape and scores.shape == golden_scores.shape:
                assignment, matched_iou = match_instances(boxes, golden_boxes)
                matched_scores = golden_scores[assignment]
                matched_boxes = golden_boxes[assignment]
                record.update({
                    "instances_reordered_vs_golden": int(np.count_nonzero(assignment != np.arange(len(assignment)))),
                    "min_matched_box_iou": float(np.min(matched_iou)),
                    "max_score_abs_diff": float(np.max(np.abs(scores - matched_scores))),
                    "max_box_abs_diff_pixels": float(np.max(np.abs(boxes - matched_boxes))),
                    "rank_order_max_score_abs_diff": float(np.max(np.abs(scores - golden_scores))),
                    "rank_order_max_box_abs_diff_pixels": float(np.max(np.abs(boxes - golden_boxes))),
                })
            else:
                record.update({
                    "instances_reordered_vs_golden": None, "min_matched_box_iou": None,
                    "max_score_abs_diff": None, "max_box_abs_diff_pixels": None,
                    "rank_order_max_score_abs_diff": None, "rank_order_max_box_abs_diff_pixels": None,
                })
            records.append(record)
            require(record["instances"] == expected_counts[name],
                    f"{name}: expected {expected_counts[name]} instances, got {record['instances']}")
            require(record["union_mask_iou"] >= 0.99,
                    f"{name}: union Mask IoU {record['union_mask_iou']:.6f} is below 0.99")
            require(record["min_matched_box_iou"] is not None and record["min_matched_box_iou"] >= 0.95,
                    f"{name}: minimum matched box IoU is below 0.95")
            if args.strict_reference:
                require(record["max_score_abs_diff"] is not None and record["max_score_abs_diff"] <= 1e-3,
                        f"{name}: matched score difference exceeds 1e-3")
                require(record["max_box_abs_diff_pixels"] is not None and record["max_box_abs_diff_pixels"] <= 1.0,
                        f"{name}: matched box difference exceeds 1 pixel")
            elif (record["max_score_abs_diff"] is not None and record["max_score_abs_diff"] > 1e-3) or (
                    record["max_box_abs_diff_pixels"] is not None and record["max_box_abs_diff_pixels"] > 1.0):
                precision_notes.append(
                    f"{name}: cross-architecture drift accepted "
                    f"(score={record['max_score_abs_diff']:.6f}, box={record['max_box_abs_diff_pixels']:.3f}px)"
                )
            require(all(item.id == index for index, item in enumerate(result.instances, 1)),
                    f"{name}: instance IDs are not sequential")
            require(all(result.instances[i].score >= result.instances[i + 1].score
                        for i in range(len(result.instances) - 1)), f"{name}: instances are not score-sorted")

        sample = images["41_0"][:128, :128]
        require(model.predict(np.asfortranarray(sample), "gold wire").mask.shape == (128, 128),
                "non-contiguous NumPy input failed")
        require(model.predict(sample[..., 0], "gold wire").mask.shape == (128, 128), "grayscale input failed")
        alpha = np.full(sample.shape[:2] + (1,), 255, np.uint8)
        require(model.predict(np.concatenate((sample, alpha), axis=2), "gold wire").mask.shape == (128, 128),
                "BGRA input failed")

        for _ in range(10):
            begin = time.perf_counter(); result = model.predict(images["41_0"], "gold wire")
            run_seconds.append(time.perf_counter() - begin)
            digests.append(hashlib.sha256(result.mask).hexdigest())
    finally:
        model.close()

    new_logs = set((root / "logs").glob("sam3_worker_*.log")) - before_logs
    worker_log = max(new_logs, key=lambda item: item.stat().st_mtime)
    log = worker_log.read_text(encoding="utf-8")
    predictions = re.findall(r"text_cache_hit=(\d+).*?device_used_bytes=(\d+)", log)
    last_ten = predictions[-10:]
    text_cache_ok = len(last_ten) == 10 and all(int(item[0]) == 1 for item in last_ten[1:])
    memory_stable = len(last_ten) == 10 and len({int(item[1]) for item in last_ten[-5:]}) == 1
    masks_identical = len(set(digests)) == 1
    require(text_cache_ok, "same-prompt text cache did not remain hot")
    require(memory_stable, "device memory changed during the last five runs")
    require(masks_identical, "the ten repeated union Masks were not identical")

    second_started = time.perf_counter()
    second = SAM3(root)
    second_initialization_seconds = time.perf_counter() - second_started
    second.close()
    dry_run = subprocess.run([str(root / "sam3_engine_builder.exe"), "--package-root", str(root), "--dry-run"],
                             check=True, capture_output=True, text=True, encoding="utf-8")
    cache_hit = "cache_hit=1" in dry_run.stdout
    if not args.allow_bundled_development_engines:
        require(cache_hit, "the second Builder dry-run did not report cache_hit=1")
    report = {
        "status": "PASS" if not failures else "FAIL", "validation_failures": failures, "images": records,
        "acceptance_policy": "strict_same_engine_reference" if args.strict_reference else "cross_architecture_deployment",
        "non_blocking_precision_notes": precision_notes,
        "first_initialization_seconds": first_initialization_seconds,
        "second_initialization_seconds": second_initialization_seconds,
        "builder_second_run_cache_hit": cache_hit,
        "development_bundled_engines_override": args.allow_bundled_development_engines,
        "ten_runs_all_masks_identical": masks_identical,
        "second_same_prompt_text_cache_hit": text_cache_ok,
        "last_five_no_device_memory_growth": memory_stable,
        "last_five_average_client_seconds": sum(run_seconds[-5:]) / 5,
        "worker_log": str(worker_log.relative_to(root)),
        "builder_dry_run": dry_run.stdout.splitlines(),
    }
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / "target_acceptance_runtime.json").write_text(serialized + "\n", encoding="utf-8")
    if args.verbose:
        print(serialized)
    else:
        for record in records:
            print(f"{record['image']} 测试完毕：{record['instances']} 个实例，union Mask IoU={record['union_mask_iou']:.6f}")
        print("Engine 缓存与 41_0 Golden Mask 自检：已完成" if cache_hit else "Engine 缓存：未就绪")
        print("10 次重复推理、文本缓存和显存稳定性测试：已完成")
        if failures:
            print(f"SAM3 SDK 部署失败：{'; '.join(failures)}")
        else:
            if precision_notes:
                print("跨 GPU 架构的非阻断精度漂移：已按部署策略接受")
            print("SAM3 SDK 部署完毕")
        print("详细报告：reports\\target_acceptance_runtime.json")
    if failures:
        raise AssertionError(f"target acceptance failed; see reports/target_acceptance_runtime.json ({len(failures)} checks)")


if __name__ == "__main__":
    main()

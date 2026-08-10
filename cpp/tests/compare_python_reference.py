from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def reference_child(image_path: Path, output_path: Path, model_dir: Path) -> None:
    """Run the Python TensorRT SDK alone so it never shares GPU memory with Worker."""
    sys.path.insert(0, str(ROOT))
    from sam3_sdk import SAM3

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"could not read {image_path}")
    model = SAM3(model_dir=model_dir)
    result = model.predict_instances(image, "gold wire")
    order = np.argsort(-result.scores, kind="stable")
    np.savez_compressed(
        output_path,
        masks=result.masks[order],
        scores=result.scores[order],
        boxes=result.boxes[order],
        union_mask=result.union_mask,
    )


def rasterize_external(contours: tuple[np.ndarray, ...], shape: tuple[int, int]) -> np.ndarray:
    raster = np.zeros(shape, np.uint8)
    if contours:
        cv2.drawContours(raster, [item.reshape(-1, 1, 2) for item in contours], -1, 255, cv2.FILLED)
    return raster


def external_reference(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raster = np.zeros_like(mask)
    if contours:
        cv2.drawContours(raster, contours, -1, 255, cv2.FILLED)
    return raster


def iou(left: np.ndarray, right: np.ndarray) -> float:
    left = left != 0
    right = right != 0
    union = np.logical_or(left, right).sum(dtype=np.int64)
    return 1.0 if union == 0 else float(np.logical_and(left, right).sum(dtype=np.int64) / union)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare native C++ and Python FP32 SDKs")
    parser.add_argument("package", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference-model-dir", type=Path, default=ROOT / "python" / ".artifacts" / "models")
    parser.add_argument("--reference-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--image", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference_child:
        reference_child(args.image.resolve(), args.output.resolve(), args.reference_model_dir.resolve())
        return

    package = args.package.resolve()
    expected = {"3_2d.jpg": 60, "41_0.jpg": 13}
    with tempfile.TemporaryDirectory(prefix="sam3_parity_") as temporary:
        temporary = Path(temporary)
        references: dict[str, Path] = {}
        for name in expected:
            output = temporary / f"{name}.npz"
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), str(package), "--reference-child",
                 "--image", str(package / "data" / name), "--output", str(output),
                 "--reference-model-dir", str(args.reference_model_dir.resolve())],
                check=True,
            )
            references[name] = output

        sys.path.insert(0, str(package))
        from sam3_native import SAM3

        records = []
        with SAM3(package, timeout_seconds=300) as model:
            for name, expected_count in expected.items():
                image = cv2.imread(str(package / "data" / name), cv2.IMREAD_COLOR)
                native = model.predict(image, "gold wire")
                with np.load(references[name]) as reference:
                    scores = reference["scores"]
                    boxes = reference["boxes"]
                    masks = reference["masks"]
                    union_mask = reference["union_mask"]
                    if len(native.instances) != expected_count or len(scores) != expected_count:
                        raise AssertionError(f"{name}: counts {len(native.instances)}/{len(scores)}")
                    native_scores = np.asarray([item.score for item in native.instances], np.float32)
                    native_boxes = np.asarray([item.box for item in native.instances], np.float32)
                    contour_ious = []
                    for index, instance in enumerate(native.instances):
                        contour_ious.append(iou(rasterize_external(instance.contours, image.shape[:2]),
                                                external_reference(masks[index])))
                    record = {
                        "image": name,
                        "instances": len(native.instances),
                        "union_mask_iou": iou(native.mask, union_mask),
                        "max_score_abs_diff": float(np.max(np.abs(native_scores - scores))),
                        "max_box_abs_diff_pixels": float(np.max(np.abs(native_boxes - boxes))),
                        "min_external_contour_iou": min(contour_ious),
                        "mean_external_contour_iou": float(np.mean(contour_ious)),
                    }
                    assert record["union_mask_iou"] >= 0.99, record
                    assert record["max_score_abs_diff"] <= 1e-3, record
                    assert record["max_box_abs_diff_pixels"] <= 1.0, record
                    assert record["min_external_contour_iou"] >= 0.999, record
                    records.append(record)

    report = {"reference": "Python FP32 SDK using the identical engine files",
              "reference_model_dir": str(args.reference_model_dir.resolve()), "images": records}
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    print(serialized)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

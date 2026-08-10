from pathlib import Path
import time

import cv2
import numpy as np

from sam3_sdk import SAM3


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_PATH = PROJECT_ROOT / "common" / "test_data" / "3_2d.jpg"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / ".artifacts" / "example"


def main() -> None:
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise RuntimeError(f"无法读取测试图片：{IMAGE_PATH}")
    model = SAM3()
    model.predict(image, "gold wire")
    started = time.perf_counter()
    result = model.predict_instances(image, "gold wire")
    print(f"预热后推理耗时：{time.perf_counter() - started:.3f} 秒，实例数：{result.count}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    color = np.zeros_like(image)
    color[result.union_mask > 0] = (0, 0, 255)
    overlay = cv2.addWeighted(image, 1.0, color, 0.45, 0.0)
    cv2.imwrite(str(OUTPUT_DIR / "mask.png"), result.union_mask)
    cv2.imwrite(str(OUTPUT_DIR / "overlay.jpg"), overlay)
    print(f"结果已保存到：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()

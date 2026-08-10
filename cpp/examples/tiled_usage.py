from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sam3_native import SAM3

image = cv2.imread(str(ROOT / "data" / "3_2d.jpg"), cv2.IMREAD_COLOR)
if image is None:
    raise RuntimeError("could not read data/3_2d.jpg")

with SAM3(ROOT) as model:
    result = model.predict(image, "gold wire", 1024, 0.1)

output = ROOT / ".artifacts" / "example"
output.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(output / "3_2d_tiled_mask.png"), result.mask)
print("instances:", len(result.instances), "mask:", result.mask.shape, result.mask.dtype)

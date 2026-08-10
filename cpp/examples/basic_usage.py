from pathlib import Path
import sys

import cv2

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from sam3_native import SAM3

image = cv2.imread(str(root / "data" / "41_0.jpg"), cv2.IMREAD_COLOR)
with SAM3(root) as model:
    result = model.predict(image, "gold wire")

print("instances:", len(result.instances), "mask:", result.mask.shape, result.mask.dtype)
for instance in result.instances:
    print(instance.id, instance.score, instance.box.tolist(), len(instance.contours))
output = root / ".artifacts" / "example"
output.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(output / "41_0_union_mask.png"), result.mask)

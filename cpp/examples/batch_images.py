from pathlib import Path
import sys

import cv2


root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from sam3_native import SAM3

output = root / ".artifacts" / "example"
output.mkdir(parents=True, exist_ok=True)
with SAM3(root) as model:
    for image_path in (root / "data").glob("*.jpg"):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        result = model.predict(image, "gold wire")
        cv2.imwrite(str(output / f"{image_path.stem}_mask.png"), result.mask)
        print(image_path.name, len(result.instances))

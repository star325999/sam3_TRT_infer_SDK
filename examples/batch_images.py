from pathlib import Path

import cv2
from sam3_sdk import SAM3

model = SAM3()
image_dir = Path(r"D:\path\to\images")
for image_path in image_dir.glob("*.jpg"):
    image = cv2.imread(str(image_path))
    mask = model.predict(image, "gold wire")
    cv2.imwrite(str(image_path.with_name(image_path.stem + "_mask.png")), mask)

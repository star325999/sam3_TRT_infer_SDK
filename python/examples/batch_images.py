from pathlib import Path
import argparse

import cv2
from sam3_sdk import SAM3


parser = argparse.ArgumentParser()
parser.add_argument("image_dir", type=Path)
parser.add_argument("--prompt", default="gold wire")
args = parser.parse_args()
output = Path(__file__).resolve().parents[1] / ".artifacts" / "batch"
output.mkdir(parents=True, exist_ok=True)
model = SAM3()
for image_path in args.image_dir.glob("*.jpg"):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        continue
    mask = model.predict(image, args.prompt)
    cv2.imwrite(str(output / f"{image_path.stem}_mask.png"), mask)
    print(f"{image_path.name} 推理完毕")

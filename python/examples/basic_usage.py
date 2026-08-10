from pathlib import Path
import argparse

import cv2
from sam3_sdk import SAM3


parser = argparse.ArgumentParser()
parser.add_argument("image", type=Path)
parser.add_argument("--prompt", default="gold wire")
args = parser.parse_args()
image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
if image is None:
    raise RuntimeError(f"无法读取图片：{args.image}")
output = Path(__file__).resolve().parents[1] / ".artifacts" / "example"
output.mkdir(parents=True, exist_ok=True)
model = SAM3()
mask = model.predict(image, args.prompt)
cv2.imwrite(str(output / "mask.png"), mask)
print(f"推理完毕：{mask.shape}，输出：{output}")

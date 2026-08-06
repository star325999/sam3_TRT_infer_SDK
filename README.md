# SAM3 TensorRT Python SDK

This package runs the fine-tuned SAM3 gold-wire model using three persistent TensorRT engines.

```python
from sam3_sdk import SAM3
import cv2

model = SAM3()
image = cv2.imread(r"D:\path\to\image.jpg")
mask = model.predict(image, "gold wire")
cv2.imwrite("mask.png", mask)
```

For multiple images, create `SAM3()` once:

```python
from pathlib import Path
import cv2
from sam3_sdk import SAM3

model = SAM3()
for image_path in Path(r"D:\path\to\images").glob("*.jpg"):
    image = cv2.imread(str(image_path))
    mask = model.predict(image, "gold wire")
    cv2.imwrite(str(image_path.with_name(image_path.stem + "_mask.png")), mask)
```

`numpy.ndarray` input is interpreted as OpenCV BGR. Output is an original-resolution `uint8` mask containing 0 and 255. `predict_instances()` additionally returns per-instance masks, scores, xyxy boxes, instance map, count and union mask.

## Requirements

- Windows, Python 3.11
- NVIDIA driver compatible with CUDA 12.x
- NVIDIA GPU compute capability 12.0 for the included engines
- TensorRT 10.16.1.11 Python package and its `bin` directory on `PATH`
- Dependencies in `requirements.txt`

Install the generated wheel with `python -m pip install --no-deps dist\sam3_tensorrt_sdk-1.0.0-py3-none-any.whl`. TensorRT and CUDA DLLs are host prerequisites and are not bundled.

The engines are GPU-architecture and TensorRT-version specific. To rebuild, place compatible ONNX files in `outputs/onnx/`, edit the fixed paths/precision map at the top of `scripts/build_engines.py`, then run it in the `sam3` Conda environment.

Common failures: a TensorRT version mismatch raises `ModelCompatibilityError`; deserialization failure usually means a different GPU architecture or corrupt engine; missing DLL errors require adding `TensorRT-10.16.1.11\bin` and the CUDA runtime directories to `PATH`; invalid image/prompt errors report the expected contract.

Accuracy details, including the documented complex-RoPE limitation, are in `docs/conversion_notes.md` and `docs/known_limitations.md`.

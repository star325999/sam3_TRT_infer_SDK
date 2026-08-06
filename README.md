# SAM3 TensorRT Python SDK

本软件包使用 3 个常驻 TensorRT Engine 运行经过微调的 SAM3 金线分割模型。

## 基本用法

```python
from sam3_sdk import SAM3
import cv2

model = SAM3()
image = cv2.imread(r"D:\path\to\image.jpg")
mask = model.predict(image, "gold wire")
cv2.imwrite("mask.png", mask)
```

处理多张图片时，只需创建一次 `SAM3()`：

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

输入的 `numpy.ndarray` 默认按 OpenCV BGR 色彩顺序解释。输出为与原图尺寸相同的 `uint8` Mask，其中背景值为 0，前景值为 255。

`predict_instances()` 还会返回：

- 各实例的独立 Mask；
- 实例置信度；
- xyxy 格式边界框；
- 实例 ID 图；
- 实例数量；
- 所有实例的合并 Mask。

## 环境要求

- Windows、Python 3.11；
- 与 CUDA 12.x 兼容的 NVIDIA 驱动；
- 对于随附 Engine，需要使用计算能力为 12.0 的 NVIDIA GPU；
- TensorRT 10.16.1.11 Python 包，并将其 `bin` 目录加入 `PATH`；
- `requirements.txt` 中列出的依赖。

## 安装

安装已生成的平台 wheel：

```powershell
python -m pip install --no-deps dist\sam3_tensorrt_sdk-1.0.0-cp311-cp311-win_amd64.whl
```

TensorRT 和 CUDA DLL 属于宿主机前置条件，不包含在 wheel 中。

## Engine 兼容性与重新构建

TensorRT Engine 与构建时的 GPU 架构及 TensorRT 版本绑定。随附 Engine 面向：

- TensorRT 10.16.1.11；
- NVIDIA GPU 计算能力 12.0；
- Windows CPython 3.11。

如需为其他环境重新构建，请将兼容的 ONNX 文件放入 `outputs/onnx/`，按需修改 `scripts/build_engines.py` 顶部的固定路径和精度映射，然后在 `sam3` Conda 环境中运行：

```powershell
conda run -n sam3 --no-capture-output python scripts/build_engines.py
```

## 常见错误排查

- TensorRT 版本不一致：SDK 会抛出 `ModelCompatibilityError`；
- Engine 反序列化失败：通常表示 GPU 架构不同，或者 Engine 文件已损坏；
- 缺少 DLL：将 `TensorRT-10.16.1.11\bin` 和 CUDA Runtime 目录加入 `PATH`；
- 图片或提示词无效：SDK 会在异常消息中说明所需输入格式；
- 输入 NumPy 图片必须为 `uint8`。默认接受 BGR，也支持灰度图和 BGRA 图。

精度对比和 complex-RoPE 已知限制详见 `docs/conversion_notes.md` 与 `docs/known_limitations.md`。

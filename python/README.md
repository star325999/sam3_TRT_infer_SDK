# Python TensorRT 方案复现指南

## 环境

Windows x64、NVIDIA 驱动、CUDA 12.8、TensorRT 10.16.1.11、Python 3.11（开发验收版本）。创建 `sam3` 环境并安装 `requirements.txt`；ONNX 导出还需要与官方 SAM3 匹配的 PyTorch，并以 editable 方式安装 `../common/vendor/sam3-main`。设置：

```powershell
$env:SAM3_TRT_ROOT='D:\deps\TensorRT-10.16.1.11'
$env:SAM3_CUDA_ROOT='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
```

TensorRT 与 CUDA 不放进源码树。准确版本和官方地址见 `../common/dependency_lock.json`。

## 从 PT 到 Wheel

可从任何当前目录执行：

```powershell
powershell -ExecutionPolicy Bypass -File D:\src\sam3\python\reproduce_all.ps1
```

脚本依次执行：

1. `common/conversion/extract_model_weights.py`：从 9 GB Trainer checkpoint 提取 1134 个 FP32 模型 Tensor；已有生产精简权重时逐项校验并跳过。
2. `run_pytorch_baseline.py`：加载生产 FP32 PT，在 `3_2d.jpg` 上建立基线。
3. `export_onnx.py`：严格加载生产权重，opset 20 导出固定 1008×1008 的 vision、text、decoder。
4. `validate_onnx.py`：ONNX checker、ORT 分段/端到端与 PyTorch 图兼容性验证。
5. `python/tools/build_engines.py`：用 `trtexec`、8 GiB workspace 构建当前 GPU 的三段 FP32 Engine。
6. 推理、pytest、10 次稳定性/文本缓存测试。
7. `package_sdk.py`：在隔离 staging 中构建带 Engine 的 Wheel。

中间输出分别位于 `common/.artifacts/` 和 `python/.artifacts/`。Engine 与 GPU 架构、TensorRT 版本有关，换显卡或 TensorRT 后必须重建。

## 使用

```python
import cv2
from sam3_sdk import SAM3

image = cv2.imread('image.jpg')
model = SAM3()                         # 或 SAM3(model_dir=...)
mask = model.predict(image, 'gold wire')
detail = model.predict_instances(image, 'gold wire')
print(mask.shape, detail.count, detail.scores, detail.boxes)
```

开发源码可设置 `PYTHONPATH=<repo>/python/src`；Engine 目录可用 `SAM3_MODEL_DIR` 指定。示例见 `examples/`。

## 常见错误

- 找不到 metadata/Engine：完整运行构建脚本，不要只复制 `.engine`。
- Engine 反序列化失败：它来自另一 GPU 架构或 TensorRT 版本，删除 `.artifacts/models` 后重建。
- `nvinfer*.dll`/CUDA DLL 缺失：确认 `SAM3_TRT_ROOT/bin` 和 CUDA runtime 可见。
- 首次推理约 9 秒：大图逐实例 CPU 后处理占主要时间；vision/decoder 本身约 0.3 秒。
- `ModuleNotFoundError`：安装 Wheel，或把 `python/src` 加入 `PYTHONPATH`，编辑器能跳转不代表运行解释器已安装包。

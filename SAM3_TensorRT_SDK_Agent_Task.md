# SAM3 PyTorch → TensorRT Python SDK 自动开发任务

## 1. 最终目标

以**当前目录**作为唯一工作目录，自动完成以下完整链路：

```text
SAM3 官方 PyTorch 推理
        ↓
确认文本提示推理正确
        ↓
参考 SAM3-TENSORRT-PYTHON-main 导出 ONNX
        ↓
验证 ONNX 与 PyTorch 输出一致性
        ↓
构建 TensorRT Engine
        ↓
实现 TensorRT Python 推理
        ↓
封装为可供外部 Python 软件调用的 sam3_sdk
```

最终必须支持以下调用方式：

```python
from sam3_sdk import SAM3

model = SAM3()
mask = model.predict(image, "gold wire")
```

要求：

- `SAM3()` 只初始化一次模型、Tokenizer、TensorRT Runtime、Execution Context 和 Engine。
- 连续推理多张图片时不得重复加载模型或 Engine。
- `predict()` 每次只处理当前图片和文本提示。
- `mask` 返回与原图同宽高的 `numpy.ndarray`。
- 默认 `mask.dtype == np.uint8`。
- 可额外提供实例级接口，但不得改变上述最小调用方式。

多图推理必须成功：

```python
from sam3_sdk import SAM3
import cv2

model = SAM3()

for image_path in image_paths:
    image = cv2.imread(image_path)
    mask = model.predict(image, "gold wire")
```
其中result结构至少包含：
- result.masks         # shape: (N, H, W)，每根金线一张独立Mask
- result.scores        # shape: (N,)，每个实例的置信度
- result.boxes         # shape: (N, 4)，每个实例的xyxy边界框
- result.instance_map  # shape: (H, W)，实例ID图
- result.count         # 实例数量N
- result.union_mask    # shape: (H, W)，所有实例合并后的可选二值Mask
---

## 2. 当前已有资源

当前工作目录预计已经包含：

- SAM3 官方源码。
- SAM3 官方模型权重，例如 `sam3.pt` 。
- SAM3 金线检测微调权重`checkpoints_5.pt`
- `SAM3-TENSORRT-PYTHON-main` 源码。
- TensorRT Windows 预编译包。
- TensorRT 10.16.1.11。
- TensorRT Python 3.11 wheel 已安装。
- PyTorch CUDA 12.8 环境。
- Python 3.11 Conda 环境 `sam3`。
- CUDA Toolkit。
- 一张或多张推理测试图片。

不要假设目录的确切名称和层级。开始工作后先扫描当前目录，自动识别：

- SAM3 官方源码位置。
- SAM3-TENSORRT-PYTHON-main 位置。
- 模型权重位置。
- 测试图片位置。
- TensorRT 的 `bin`、`lib`、`include` 和 `python` 位置。
- 已有脚本、ONNX、Engine 和测试结果。

如果存在多个候选文件，优先根据源码配置、文件名、模型加载代码和文件大小判断；仍不能确定时，将候选项记录到日志，并选择最可能正确的一项继续验证。

---

## 3. Agent 工作规则

### 3.1 必须实际执行和测试

不得只生成示例代码或文档后宣称完成。必须实际完成：

1. 环境检查。
2. PyTorch 推理。
3. ONNX 导出。
4. ONNX 推理验证。
5. TensorRT Engine 构建。
6. TensorRT 推理。
7. PyTorch、ONNX、TensorRT 三方结果对比。
8. SDK 封装。
9. 多图片连续推理测试。
10. 最终打包与导入测试。

### 3.2 允许自动安装依赖

如果缺少 Python 包：

1. 确认当前环境是 `sam3`。
2. 使用：

```powershell
python -m pip install <package>
```

3. 不要安装到 `base`。
4. 不要随意升级或降级已经可用的 PyTorch、CUDA、TensorRT。
5. 遇到冲突时先分析依赖，再做最小修改。
6. 将所有新增或变更的包记录到：

```text
docs/installed_dependencies.md
```

7. 最终生成：

```text
requirements.txt
environment_report.txt
```

### 3.3 持续修改和测试

遇到错误时持续循环：

```text
运行
 ↓
保存完整错误日志
 ↓
定位源码与输入输出
 ↓
最小修改
 ↓
重新运行
 ↓
继续验证
```

不要因为第一次导出或推理失败就停止。

只有遇到以下硬阻塞时才允许停止：

- 必需模型权重确实不存在。
- 当前 SAM3 模型与参考 TensorRT 项目完全不兼容且无法合理适配。
- TensorRT 明确不支持关键算子，参考源码也没有插件或替代实现。
- 显存不足且通过 FP16、降低测试尺寸、分模块构建等方法仍无法继续。
- 文件损坏或权限问题无法修复。

停止时必须给出：

- 已完成内容。
- 具体阻塞点。
- 完整错误信息。
- 已尝试方案。
- 下一步最小解决方案。

### 3.4 不得伪造成功

以下情况不能算完成：

- 仅能 `import tensorrt`。
- 仅生成 ONNX，但无法实际推理。
- 仅生成 Engine，但无法加载或执行。
- TensorRT 输出为空、随机或全背景。
- TensorRT Mask 与 PyTorch Mask 明显不一致。
- 每次 `predict()` 都重新加载 Engine。
- SDK 依赖当前工作目录才能运行。
- 示例代码不能从项目外部导入。

---

## 4. 推荐最终目录结构

可以根据参考项目实际结构调整，但最终至少形成：

```text
项目根目录/
│
├── sam3_sdk/
│   ├── __init__.py
│   ├── sam3.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── postprocessing.py
│   ├── trt_engine.py
│   ├── tokenizer.py
│   ├── exceptions.py
│   └── models/
│       ├── *.engine
│       ├── engine_metadata.json
│       └── 其他运行必需文件
│
├── scripts/
│   ├── inspect_environment.py
│   ├── run_pytorch_baseline.py
│   ├── export_onnx.py
│   ├── validate_onnx.py
│   ├── build_engines.py
│   ├── run_trt_inference.py
│   ├── compare_backends.py
│   └── package_sdk.py
│
├── tests/
│   ├── test_import.py
│   ├── test_single_image.py
│   ├── test_multiple_images.py
│   ├── test_repeated_prompts.py
│   ├── test_invalid_inputs.py
│   └── test_backend_consistency.py
│
├── outputs/
│   ├── pytorch/
│   ├── onnx/
│   ├── tensorrt/
│   ├── comparisons/
│   └── logs/
│
├── docs/
│   ├── installed_dependencies.md
│   ├── architecture.md
│   ├── conversion_notes.md
│   ├── benchmark.md
│   └── known_limitations.md
│
├── examples/
│   ├── basic_usage.py
│   └── batch_images.py
│
├── pyproject.toml
├── requirements.txt
├── environment_report.txt
├── README.md
└── FINAL_REPORT.md
```

不得删除或覆盖原始 SAM3 官方源码、参考项目和模型权重。

---

## 5. 阶段一：环境与资源检查

创建并运行：

```text
scripts/inspect_environment.py
```

至少检查并记录：

- Python 版本与路径。
- 当前 Conda 环境。
- PyTorch 版本。
- `torch.version.cuda`。
- `torch.cuda.is_available()`。
- GPU 名称。
- GPU Compute Capability。
- TensorRT 版本。
- `trtexec.exe` 实际路径。
- CUDA Toolkit 路径。
- 当前 `PATH` 中 TensorRT 和 CUDA 路径。
- ONNX 和 ONNX Runtime 版本。
- 可用显存。
- SAM3 源码路径。
- 参考 TensorRT 项目路径。
- 权重路径。
- 测试图片路径。

输出：

```text
environment_report.txt
```

必须确认：

```text
Python 3.11
PyTorch CUDA 可用
TensorRT Python 可导入
trtexec 可运行
测试图片可读取
SAM3 权重可读取
```

---

## 6. 阶段二：跑通官方 PyTorch 基线

优先复用 SAM3 官方源码中的模型构建、预处理、文本编码和后处理逻辑，不要凭经验重写。

创建：

```text
scripts/run_pytorch_baseline.py
```

要求：

- 路径直接写在脚本顶部变量中，不使用 `argparse`。
- 自动查找权重和测试图片。
- 使用 GPU 推理。
- 使用文本提示 `gold wire`。
- 保存原始输出、二值 Mask、叠加可视化、置信度或实例信息。
- 至少预热一次后再统计正式耗时。
- 记录显存峰值。

输出到：

```text
outputs/pytorch/
```

记录：

- 模型初始化时间。
- 图像编码时间。
- 文本编码时间。
- Decoder 时间。
- 总推理时间。

如果官方接口支持图像特征缓存，应验证同一张图片使用多个 Prompt 时是否可复用图像特征。

---

## 7. 阶段三：分析参考 TensorRT 项目

详细阅读：

```text
SAM3-TENSORRT-PYTHON-main
```

确认它实际支持的：

- SAM3 版本与权重格式。
- 模块划分。
- 输入输出名称和 Shape。
- 输入尺寸。
- ONNX opset。
- 动态 Shape。
- Tokenizer。
- 文本编码器。
- 图像编码器。
- Prompt/Geometry Encoder。
- Decoder。
- 后处理。
- TensorRT 插件。
- CUDA 内存管理方式。

不得预先假设一定导出四个独立 Engine。应以参考源码真实实现为准，可能出现：

- 多个 Engine。
- 部分模块仍由 Python、PyTorch 或 NumPy 执行。
- Tokenizer 留在 CPU。
- 文本编码器和 Decoder 合并。
- 图像编码器单独导出。
- 后处理不进入 TensorRT。

将分析写入：

```text
docs/architecture.md
```

必须明确：

```text
PyTorch 模块 → ONNX 文件 → TensorRT Engine → SDK 调用关系
```

---

## 8. 阶段四：导出 ONNX

优先复用参考项目的导出脚本。

如果参考项目不能直接加载当前 SAM3 模型：

1. 对比官方源码和参考项目模型构建方式。
2. 对比 checkpoint keys。
3. 对比 forward 输入输出。
4. 做最小适配。
5. 不要大范围修改官方源码。
6. 适配代码放入 `scripts/` 或独立 adapter 文件。

创建统一入口：

```text
scripts/export_onnx.py
```

要求：

- 路径写在脚本顶部变量中，不使用命令行参数。
- 使用 `model.eval()`。
- 禁用梯度。
- 使用与官方推理一致的预处理。
- 明确 ONNX opset。
- 明确输入输出名称。
- 仅对确实变化的轴设置动态轴。
- 保存每个模块输入输出 Shape 和 dtype。
- 运行 `onnx.checker.check_model()`。
- 检查文件不是空文件。
- 避免静默导出错误结果。

ONNX 输出到：

```text
outputs/onnx/
```

同时生成：

```text
outputs/onnx/onnx_metadata.json
```

至少记录：

- 文件名。
- opset。
- 输入名称。
- 输出名称。
- 静态或动态 Shape。
- dtype。
- 导出时间。
- 源模型权重。
- 源码目录或 Git commit 信息。

---

## 9. 阶段五：验证 ONNX 推理

在构建 TensorRT 前必须先用 ONNX Runtime 验证。

创建：

```text
scripts/validate_onnx.py
```

要求：

- 使用同一张测试图片和相同 Prompt。
- 使用与 PyTorch 完全相同的预处理和后处理。
- 对比分模块输出和最终 Mask。

至少记录：

- 最大绝对误差。
- 平均绝对误差。
- Mask IoU。
- 前景像素差异比例。
- 是否存在 NaN/Inf。
- ONNX 推理耗时。

建议验收：

```text
最终二值 Mask IoU ≥ 0.95
```

如果无法达到，必须在 `docs/conversion_notes.md` 中说明原因和实际结果。

ONNX 验证通过前，不要进入 TensorRT Engine 构建。

---

## 10. 阶段六：构建 TensorRT Engine

创建：

```text
scripts/build_engines.py
```

脚本必须：

- 自动找到 `trtexec.exe`。
- 自动读取 ONNX metadata。
- 为每个 ONNX 生成正确构建命令。
- 自动创建输出目录。
- 保存完整构建日志。
- 检查返回码。
- 检查 Engine 文件大小。
- 构建后立即尝试反序列化 Engine。
- 不要仅凭文件存在判断成功。

TensorRT 版本：

```text
10.16.1.11
```

默认精度：

```text
FP16
```

仅在必要时让个别模块或层回退 FP32。

对于动态 Shape：

- 使用真实输入名称。
- 正确配置 `--minShapes`、`--optShapes`、`--maxShapes`。
- 不要猜输入名称。
- 从 ONNX graph 或参考源码读取。

Engine 输出到：

```text
sam3_sdk/models/
```

生成：

```text
sam3_sdk/models/engine_metadata.json
```

至少记录：

- TensorRT 版本。
- GPU 名称。
- Compute Capability。
- ONNX 来源。
- Engine 文件名。
- 输入输出名称和 Shape。
- 精度模式。
- 构建命令。
- 构建时间。

注意：TensorRT Engine 通常与 TensorRT 版本和 GPU 架构相关。不要声明 Engine 可在任意 GPU 或任意 TensorRT 版本直接使用。SDK 初始化时应校验版本并给出清晰错误。

---

## 11. 阶段七：实现 TensorRT Python Runtime

创建：

```text
sam3_sdk/trt_engine.py
```

要求兼容 TensorRT 10.16 Python API，必须实现：

- Engine 反序列化。
- Execution Context 创建。
- 输入输出 Tensor 枚举。
- 动态 Shape 设置。
- Host/GPU 内存分配。
- H2D。
- 异步执行。
- D2H。
- CUDA Stream 同步。
- 资源释放。
- 清晰异常信息。

优先参考 `SAM3-TENSORRT-PYTHON-main` 中已经验证过的内存管理方式。

不得使用已从 TensorRT 10 中移除的旧 API。

避免：

- 每次 `infer()` 重新读取 Engine。
- 每次 `infer()` 重新创建 Runtime。
- 不必要地频繁申请 GPU 内存。
- 输入数组非连续。
- dtype 与 Engine 不一致。
- Shape 未设置就执行。
- 异步推理后未同步。

固定 Shape 时缓存 Buffer；动态 Shape 时按 Shape 缓存 Buffer，避免每张图重复申请。

---

## 12. 阶段八：实现 `sam3_sdk.SAM3`

创建：

```text
sam3_sdk/__init__.py
sam3_sdk/sam3.py
```

`__init__.py` 必须导出：

```python
from .sam3 import SAM3
```

最终必须支持：

```python
from sam3_sdk import SAM3

model = SAM3()
mask = model.predict(image, "gold wire")
```

### 12.1 构造函数

推荐：

```python
class SAM3:
    def __init__(self, model_dir=None):
        ...
```

要求：

- `model_dir=None` 时自动使用 SDK 包内 `models`。
- 初始化时一次性加载所有 Engine。
- 初始化 Tokenizer 和必要 CPU 组件。
- 创建 CUDA Stream。
- 完成必要 Buffer 初始化。
- 检查模型文件是否齐全。
- 检查 TensorRT 版本兼容性。
- 检查 GPU 可用性。
- 不重复初始化。

### 12.2 `predict()`

接口：

```python
mask = model.predict(image, "gold wire")
```

支持：

- OpenCV BGR `numpy.ndarray`。
- RGB `numpy.ndarray` 可作为扩展，但必须明确参数或规则。
- 图片路径可作为可选扩展。

默认约定：

```text
numpy.ndarray 输入按 OpenCV BGR 处理
```

处理流程：

```text
输入校验
 ↓
预处理
 ↓
图像 Encoder
 ↓
文本 Tokenizer/Encoder
 ↓
Prompt 融合
 ↓
Decoder
 ↓
后处理
 ↓
映射回原图尺寸
 ↓
返回 uint8 二值 Mask
```

返回要求：

```text
shape = (original_height, original_width)
dtype = np.uint8
background = 0
foreground = 255
```

### 12.3 多图片重复推理

必须验证：

```python
model = SAM3()

mask1 = model.predict(image1, "gold wire")
mask2 = model.predict(image2, "gold wire")
mask3 = model.predict(image3, "person")
```

要求：

- Engine 只加载一次。
- 模型对象不重复初始化。
- 不发生显存持续增长。
- 前一张图片缓存不污染下一张。
- 不同 Prompt 正确更新文本特征。
- 可选缓存重复 Prompt 的文本 embedding。

### 12.4 可选接口

可额外提供：

```python
model.set_image(image)
mask = model.predict_text("gold wire")
```

以及：

```python
masks = model.predict_instances(image, "gold wire")
```

但最终验收仍以 `model.predict(image, prompt)` 为准。

---

## 13. 阶段九：预处理与后处理一致性

创建：

```text
sam3_sdk/preprocessing.py
sam3_sdk/postprocessing.py
```

必须复用或严格复刻官方 SAM3 的：

- RGB/BGR 转换。
- Resize。
- Letterbox 或 Padding。
- Mean/Std Normalize。
- Channel 顺序。
- dtype。
- Batch 维度。
- 坐标缩放。
- Mask resize。
- 阈值。
- 多实例合并。
- 原图尺寸恢复。

不得套用 YOLO 或普通 SAM 的预处理。

必须用同一套输入分别运行 PyTorch、ONNX Runtime、TensorRT。

---

## 14. 阶段十：正确性对比

创建：

```text
scripts/compare_backends.py
```

对同一图片和 Prompt 执行：

```text
PyTorch
ONNX Runtime
TensorRT
```

保存：

```text
outputs/comparisons/
├── pytorch_mask.png
├── onnx_mask.png
├── tensorrt_mask.png
├── pytorch_overlay.jpg
├── onnx_overlay.jpg
├── tensorrt_overlay.jpg
└── metrics.json
```

至少计算：

- PyTorch vs ONNX Mask IoU。
- PyTorch vs TensorRT Mask IoU。
- ONNX vs TensorRT Mask IoU。
- 前景像素数量。
- 最大/平均数值误差。
- 每个后端耗时。
- 显存峰值。

最低验收建议：

```text
PyTorch vs TensorRT Mask IoU ≥ 0.90
```

优先目标：

```text
PyTorch vs TensorRT Mask IoU ≥ 0.95
```

如果未达到，依次检查：

- 预处理。
- dtype。
- FP16 精度。
- 插值方式。
- 阈值。
- Tokenizer。
- 动态 Shape。
- 必要时让敏感模块使用 FP32。

---

## 15. 阶段十一：性能和稳定性测试

创建：

```text
tests/test_multiple_images.py
```

至少测试：

- 连续推理 10 次。
- 多张不同图片。
- 同一图片不同 Prompt。
- 不同图片相同 Prompt。
- 重复 Prompt embedding 缓存。
- 输入尺寸变化。
- 空 Prompt。
- 无效图片。
- 灰度图。
- BGRA 图。
- 不连续 NumPy 内存。
- 大图输入。

记录：

- 第一次推理时间。
- 预热后平均时间。
- P50。
- P95。
- 图像 Encoder 时间。
- 文本 Encoder 时间。
- Decoder 时间。
- 峰值显存。
- 10 次后显存变化。

不允许出现明显逐次显存增长。

---

## 16. 阶段十二：Python SDK 打包

创建：

```text
pyproject.toml
```

生成 wheel：

```powershell
python -m build
```

缺少构建工具时：

```powershell
python -m pip install build
```

输出：

```text
dist/*.whl
```

在当前环境测试安装：

```powershell
python -m pip install --force-reinstall dist\<生成的wheel>
```

然后切换到项目目录外部测试：

```python
from sam3_sdk import SAM3
```

确保不是因为当前目录在 `sys.path` 中才成功。

要求：

- Engine 和必要配置随 package 安装。
- 使用 `importlib.resources` 或等效方式定位包内资源。
- 不依赖当前工作目录。
- 不使用硬编码绝对路径。
- 原始 PyTorch 权重不进入最终 TRT SDK，除非运行时确实需要。
- 测试图片不进入正式 wheel。
- TensorRT/CUDA Runtime 是否随包分发必须遵守许可；不能打包时明确列为宿主机前置条件。

---

## 17. README 必须包含的使用示例

最小示例：

```python
from sam3_sdk import SAM3
import cv2

model = SAM3()
image = cv2.imread(r"D:\path\to\image.jpg")
mask = model.predict(image, "gold wire")
cv2.imwrite("mask.png", mask)
```

多图示例：

```python
from sam3_sdk import SAM3
import cv2
from pathlib import Path

model = SAM3()
image_dir = Path(r"D:\path\to\images")

for image_path in image_dir.glob("*.jpg"):
    image = cv2.imread(str(image_path))
    mask = model.predict(image, "gold wire")
    cv2.imwrite(str(image_path.with_name(image_path.stem + "_mask.png")), mask)
```

README 还必须说明：

- Python 版本。
- TensorRT 版本。
- NVIDIA 驱动要求。
- GPU 兼容限制。
- 输入颜色顺序。
- 返回 Mask 格式。
- Engine 是否与当前 GPU 绑定。
- 如何重新构建 Engine。
- 常见错误排查。

---

## 18. 最终验收条件

只有同时满足以下条件才算完成。

### PyTorch

- 官方 SAM3 模型能加载。
- 测试图片文本提示推理成功。
- 输出 Mask 和可视化正常。

### ONNX

- 所有必要模块成功导出。
- `onnx.checker` 通过。
- ONNX Runtime 可实际推理。
- ONNX 与 PyTorch 结果接近。

### TensorRT

- Engine 成功构建。
- Python 可以反序列化 Engine。
- TensorRT 可以实际推理。
- 输出不是空结果或随机结果。
- TensorRT 与 PyTorch Mask 达到合理 IoU。
- 多次推理无明显显存泄漏。

### SDK

以下代码在项目目录外部可执行：

```python
from sam3_sdk import SAM3

model = SAM3()
mask = model.predict(image, "gold wire")
```

并满足：

- 只初始化一次。
- 可连续推理多张图片。
- 返回原图尺寸 `uint8` 二值 Mask。
- 不依赖当前工作目录。
- 模型路径自动解析。
- 错误信息清晰。

### 打包

- 成功生成 wheel。
- wheel 可重新安装。
- 安装后可从项目外部导入。
- README、依赖文件、测试和最终报告齐全。

---

## 19. 最终交付文件

完成后必须保留：

```text
sam3_sdk/
dist/
examples/
tests/
scripts/
outputs/comparisons/
README.md
requirements.txt
environment_report.txt
FINAL_REPORT.md
```

`FINAL_REPORT.md` 必须包含：

1. 实际识别到的源码和模型路径。
2. 实际使用的 SAM3 版本。
3. 实际使用的 TensorRT 参考实现。
4. 安装和修改过的依赖。
5. ONNX 导出结构。
6. Engine 文件清单。
7. 每个 Engine 输入输出。
8. PyTorch/ONNX/TensorRT 对比指标。
9. 推理速度。
10. 显存占用。
11. 多图连续推理结果。
12. SDK 调用示例。
13. 已知限制。
14. 未完成事项。
15. 从零复现命令。

---

## 20. 工作优先级

严格按以下优先级：

```text
正确加载模型
>
PyTorch 结果正确
>
ONNX 结果正确
>
TensorRT 结果正确
>
SDK 接口稳定
>
多图复用模型
>
性能优化
>
打包美化
```

不要为了速度牺牲明显的分割正确性。

---

## 21. 开始执行

从当前工作目录开始：

1. 扫描目录和资源。
2. 生成环境报告。
3. 跑通官方 PyTorch 推理。
4. 分析参考 TensorRT 项目。
5. 导出并验证 ONNX。
6. 构建并验证 TensorRT Engine。
7. 实现 `sam3_sdk.SAM3`。
8. 进行三后端一致性测试。
9. 进行多图连续推理测试。
10. 打包 wheel。
11. 生成 README 和 FINAL_REPORT。

持续执行、修改、测试，直到达到验收条件或出现明确且无法绕过的硬阻塞。

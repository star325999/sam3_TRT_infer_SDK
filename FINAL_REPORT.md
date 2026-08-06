# 最终报告

## 1. 已识别的资源

- 官方源码：`sam3-main`，Git 提交为 `1707dd69c0430aff00b91cfddecf927c785d169c`。
- TensorRT 参考实现：`SAM3-TENSORRT-PYTHON-main`，记录的提交哈希相同。该项目面向 Hugging Face SAM3 结构，本项目仅参考其架构和运行时实现，没有用它进行权重重映射。
- 官方检查点：`sam3.pt`，未修改。
- 微调检查点：`checkpoints_5.pt`，使用其中的 `model` 键严格加载，缺失键和意外键均为零，文件未修改。
- 测试图片：`test_imgs/` 下共有 7 张可读取图片。
- TensorRT 发行包：`TensorRT-10.16.1.11`。

未覆盖或修改任何官方/参考源码以及原始检查点。

## 2. 环境与依赖变更

实际环境为 Python 3.11.15、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、NVIDIA GeForce RTX 5070 Ti（计算能力 12.0，CUDA 可用）、TensorRT 10.16.1.11、ONNX 1.22.0、ONNX Runtime GPU 1.28.0、CuPy 13.6.0 和 OpenCV 4.11.0。

原有 PyTorch 构建缺少 `sm_120` 内核，因此替换为 CUDA 12.8 构建。完整变更记录位于 `docs/installed_dependencies.md`，机器环境报告为 `environment_report.txt`。

## 3. PyTorch 基线

官方模型严格加载微调权重后，在 CUDA 上使用提示词 `gold wire` 对 `test_imgs/1_2d.jpg` 完成推理。结果包含 1 个实例，置信度为 0.53125，前景像素为 16,084，模型总推理时间为 0.35766 秒，PyTorch 峰值显存为 5,754,354,176 字节。

原始输出、Mask、实例图和叠加可视化位于 `outputs/pytorch/`。

## 4. ONNX 结构与验证

所有文件均使用 Opset 20：

| 文件 | 输入 | 输出 |
|---|---|---|
| `vision-encoder.onnx` | images `[1,3,1008,1008]` float32 | 3 个 FPN 特征张量和 3 个位置张量 |
| `text-encoder.onnx` | input_ids `[1,32]` int64 | language_features、language_mask、language_embeds |
| `decoder.onnx` | FPN 0/1/2、位置张量 2、语言特征/掩码 | boxes `[1,200,4]`、logits `[1,200,1]`、presence `[1,1]`、masks `[1,200,288,288]` |

所有文件均通过 `onnx.checker`，并使用 ONNX Runtime CUDA 实际执行，输出全部为有限值。ONNX 与完全对应导出路径的官方 PyTorch 计算图之间，Mask IoU 为 0.986848。元数据位于 `outputs/onnx/onnx_metadata.json`。

## 5. TensorRT Engine

全部 Engine 均在计算能力 12.0 的 GPU 上使用 TensorRT 10.16.1.11 构建，并在构建后立即通过反序列化验证：

| Engine | 精度 | 字节数 |
|---|---:|---:|
| `vision-encoder.engine` | FP32 | 1,822,446,580 |
| `text-encoder.engine` | FP32 | 1,414,327,132 |
| `decoder.engine` | FP32 | 118,852,580 |

输入、输出及精确构建命令记录在 `sam3_sdk/models/engine_metadata.json`，完整日志位于 `outputs/logs/`。

项目实际构建并测试过 FP16，但因真实推理精度不合格而弃用：vision FPN 的平均误差达到 2.545，decoder 的 Mask logit 最大误差达到 42.69。

## 6. 后端对比

同一图片和提示词的结果如下：

| 对比项 | Mask IoU | 前景像素 |
|---|---:|---:|
| 与导出兼容的 PyTorch vs ONNX | 0.986848 | 未单独保存 / 12,804 |
| ONNX vs TensorRT | 0.948861 | 12,804 / 12,615 |
| 默认 complex-RoPE PyTorch vs ONNX | 0.732414 | 16,084 / 12,804 |
| 默认 complex-RoPE PyTorch vs TensorRT | 0.760351 | 16,084 / 12,615 |

TensorRT 返回 1 个非空实例，置信度为 0.518813。可视化对比和精确指标位于 `outputs/comparisons/`。

## 7. 性能与稳定性

在 9314 × 8527 图片上预热后的 TensorRT 分阶段耗时如下：预处理 0.294 秒、视觉编码 0.253 秒、已缓存文本编码 0 秒、decoder 0.043 秒、后处理 0.452 秒，总计 1.041 秒。初始化耗时为 1.56 秒。Engine 加载后的 GPU 占用约为 10.29 GB。

针对 3 张不同尺寸图片和 2 个提示词进行的 10 次连续推理全部通过。预热后平均耗时为 1.039 秒，P50 为 1.078 秒，P95 为 1.618 秒。vision 和 decoder 各执行 10 次；由于启用了提示词缓存，text 仅执行 2 次。后 5 次推理期间 GPU 占用变化为 0 字节。`pytest` 结果为：13 项测试全部通过。

## 8. SDK 与打包

```python
from sam3_sdk import SAM3

model = SAM3()
mask = model.predict(image, "gold wire")
```

SDK 返回与原图尺寸相同、取值为 0/255 的 `uint8` 合并 Mask。`predict_instances()` 还会返回各实例的 Mask、置信度、xyxy 边界框、实例图、实例数量和合并 Mask。Engine、Execution Context、CUDA Stream 和 Buffer 均为常驻资源。

已生成 wheel：`dist/sam3_tensorrt_sdk-1.0.0-cp311-cp311-win_amd64.whl`，大小为 3,107,866,472 字节。该 wheel 已使用 `--no-deps --target` 安装至项目外的系统临时目录。从该外部工作目录中，安装后的模块成功初始化全部 Engine 并对真实图片完成推理，返回形状 `[8527,9314]`、类型 `uint8`、前景像素 12,615。验证证据位于 `outputs/tensorrt/external_install_test.json`。

## 9. 已知限制及未满足的验收项

官方默认 PyTorch 计算图使用 `view_as_complex` 实现视觉 RoPE；ONNX/TensorRT 不支持这一关键复数算子，因此导出时使用 Meta 提供的实数等价实现。

对于该单像素细金线微调模型，内核级数值差异会被显著放大：直接在官方模型中对 complex 和 real 两条路径进行 A/B 测试，Mask IoU 为 0.699826。项目测试了 4 种 ONNX 兼容的实数运算顺序，结果均与当前实数路径相同。因此，默认 PyTorch 与 TensorRT 之间没有达到建议的 0.90 IoU；但 PyTorch 导出图→ONNX→TensorRT 的转换一致性较高，TensorRT 输出也是有限且非空的。详情参见 `docs/conversion_notes.md`。

若要解决这一剩余问题，需要实现能够精确复现 complex RoPE 内核及其数值行为的 TensorRT 插件，或者重新训练/校准微调模型，使其能够适应实数导出路径。随附源码中不存在这两种实现。

## 10. 从零复现

在仓库根目录中使用 `sam3` Conda 环境，并确保 TensorRT 的 `bin` 目录位于 `PATH`：

```powershell
conda run -n sam3 --no-capture-output python scripts/inspect_environment.py
conda run -n sam3 --no-capture-output python scripts/run_pytorch_baseline.py
conda run -n sam3 --no-capture-output python scripts/export_onnx.py
conda run -n sam3 --no-capture-output python scripts/validate_onnx.py
conda run -n sam3 --no-capture-output python scripts/build_engines.py
conda run -n sam3 --no-capture-output python scripts/run_trt_inference.py
conda run -n sam3 --no-capture-output python scripts/compare_backends.py
conda run -n sam3 --no-capture-output python scripts/benchmark_stability.py
conda run -n sam3 --no-capture-output python -m pytest -q tests
conda run -n sam3 --no-capture-output python scripts/package_sdk.py
```

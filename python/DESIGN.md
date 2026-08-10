# Python 方案设计说明

## 数据流

`uint8 BGR/灰度/BGRA → 1008×1008 抗锯齿缩放/归一化 → vision Engine → FPN → text Engine（按提示缓存）→ decoder Engine → 200 个候选 → 阈值/缩放/轮廓与 union mask`。

固定 Tensor 为：images `[1,3,1008,1008]`；FPN `[1,256,288,288]`、`[1,256,144,144]`、`[1,256,72,72]`；文本 ID `[1,32]`，language features `[32,1,256]`；decoder 输出 boxes `[1,200,4]`、logits `[1,200,1]`、presence `[1,1]`、masks `[1,200,288,288]`。

## 文件职责

- `src/sam3_sdk/sam3.py`：公共 `SAM3` 生命周期、三段执行顺序、提示缓存、计时和结果组装。
- `trt_engine.py`：TensorRT 反序列化、I/O Buffer、CUDA stream、三个串行 Context 的 device-memory 管理。
- `preprocessing.py`：输入校验、通道转换、TorchVision 兼容缩放/归一化。
- `postprocessing.py`：候选阈值、原图尺度 mask/框以及输出结构。
- `tokenizer.py`、`resources/`：CLIP BPE、32 token 截断与 padding=0。
- `config.py`、`exceptions.py`：阈值/输入尺寸配置和稳定异常类型；`__init__.py` 暴露 API。
- `tools/build_engines.py`：ONNX→FP32 Engine 和 metadata；`run_trt_inference.py`、`benchmark_stability.py`、`compare_backends.py` 负责运行验收；`package_sdk.py` 负责隔离 Wheel staging。
- `tests/`：API 契约、非法输入、灰度/BGRA/非连续数组、文本缓存、共享 Context、稳定性和 ONNX/TRT 一致性。
- `common/conversion/`：权重提取、PyTorch 基线、三段 ONNX 导出和流式验证；不会生成 `[N,H,W]` 的整图临时数组。

## 生命周期和内存

Engine 初始化后缓存 GPU Buffer。vision、text、decoder 串行使用一个 stream；文本 embedding 由规范化提示词作为键缓存，同词不会重复执行 text Engine。后处理逐个保留实例放大，避免一次分配几十张原图大小 Mask。Wheel 内包含当前目标 GPU Engine、metadata 和 BPE；源码仓库不包含这些可再生文件。


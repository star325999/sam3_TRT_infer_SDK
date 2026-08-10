# C++ 隔离 SDK 设计说明

## 进程与数据流

宿主 Python ctypes → `sam3_client.dll` 句柄 → 启动 `sam3_worker.exe` → 命名管道传控制头/请求 ID → Windows File Mapping 只传一次原图和扁平结果 → Worker 专用线程串行执行 vision/text/decoder。

Client 不链接 TensorRT，因此宿主即使已载入 PyTorch/CuPy/其他 CUDA 版本也不会与 Worker 的私有 DLL 环境混用。每 GPU 只允许一个活动模型句柄。

## 文件职责与调用关系

- `include/sam3_c_api.h`：`__cdecl` 稳定 C ABI、错误码、句柄、结果查询与释放。
- `src/client.cpp`：C ABI 实现、Worker 生命周期、管道/File Mapping、同步 predict；旧 API 转发普通推理，新 API携带滑窗参数。
- `src/protocol.h`：有版本、长度、请求 ID、边界校验的 IPC 结构。
- `src/worker.cpp`：请求循环和唯一 GPU 推理线程。
- `runtime.cpp/.h`：三 Engine 加载、I/O 缓冲、单 stream、文本缓存，以及三个 `IExecutionContext` 的 USER_MANAGED 共享 device memory。
- `preprocess.cpp/.h`：BGR/灰度/BGRA 到固定输入的分离式抗锯齿双线性预处理；CLI 用于与 Python 对照。
- `tokenizer.cpp/.h`：静态 tokenizers-cpp、UTF-8/HTML、32 token、padding=0；CLI 验证 token ID。
- `postprocess.cpp/.h`：逐实例放大、`RETR_EXTERNAL + CHAIN_APPROX_SIMPLE` 外轮廓、绝对框、union mask；不保存 `[N,H,W]` 整图 masks。
- `tiled_inference.cpp/.h`：图块锚点、邻接重叠 ROI、3×3 膨胀 IoU、一对一匹配、并查集、轮廓并集和重新编号。
- `engine_builder.cpp`：GPU UUID/SM/TRT/ONNX 哈希缓存键、8 GiB workspace 顺序构建、自检与原子 ready 标记。
- `common.cpp/.h`：路径、哈希、Windows/CUDA/TensorRT 公共工具。
- `python/sam3_native/sdk.py`：纯 ctypes+NumPy 包装，把原生结果立即复制到 Python 自有内存。
- `tests/`：预处理/Tokenizer 等价、C ABI 参数和生命周期、普通/滑窗、确定性、文本缓存、显存稳定与目标机验收。

## 滑窗与输出

`tile_size` 未给出时整图推理；给出后步长为 `tile_size-round(tile_size*overlap)`，末行/列锚定原图边缘，最多 4096 块。每块复用同一 Worker、stream、Engine 和文本缓存。只比较相邻重叠块实例；公共区域膨胀 mask IoU≥0.3 时合并，组内取最高分、轮廓并集和包围框，最终按分数降序分配 ID 1..N。返回结构与普通推理完全相同。


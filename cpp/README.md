# C++/ctypes 隔离 SDK 复现指南

## 环境

开发机使用 Windows x64、VS2022 v143、CMake、CUDA 12.8 SDK、TensorRT 10.16.1.11 Full SDK 和 Python 3.11。设置 `SAM3_TRT_ROOT`、可选 `SAM3_CUDA_ROOT`；Rust/Cargo 用于编译已修补的 tokenizers-cpp。OpenCV 4.11 与 tokenizers-cpp 源码已固定在 `third_party/`。

目标机只需兼容 NVIDIA 驱动和 VC++ v14 x64 Redistributable；离线包携带 TensorRT/CUDA 所需 DLL、ONNX、Tokenizer 和多 SM builder resource。Engine 必须在目标 GPU 首次构建，不能跨 GPU 架构盲目复制。

## 从 PT 到离线 ZIP

```powershell
$env:SAM3_TRT_ROOT='D:\deps\TensorRT-10.16.1.11'
$env:SAM3_CUDA_ROOT='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
powershell -ExecutionPolicy Bypass -File D:\src\sam3\cpp\reproduce_all.ps1
```

流程为：公共 PT 校验/ONNX 导出验证 → `tools/build_dependencies.ps1` 静态构建 OpenCV core/imgproc → `tools/build_native.ps1` Release 编译 → 单元与 Python ABI 测试 → `tools/package_sdk.py --zip` → 包内 Builder 为当前 GPU 首建三段 Engine → 普通/滑窗验收。

全部产物在 `common/.artifacts/`、`cpp/.artifacts/`。可单独执行任一步；脚本均从自身位置解析根目录。

## 调用

```python
from sam3_native import SAM3

with SAM3(package_root=r'D:\sam3_sdk') as model:
    normal = model.predict(image, 'gold wire')
    tiled = model.predict(image, 'gold wire', 1024, 0.1)

print(tiled.mask.dtype, tiled.mask.shape)
for obj in tiled.instances:
    print(obj.id, obj.score, obj.box, obj.contours)
```

`mask` 是原图大小 `uint8` union mask；轮廓与 xyxy 框都是原图绝对坐标。C ABI 同时保留 `sam3_predict` 与 `sam3_predict_ex`，见 `include/sam3_c_api.h`。

## 部署与错误

解压 ZIP，安装 VC++ v14 x64 Runtime，运行 `sam3_engine_builder.exe --package-root .`，然后运行验收脚本或 ctypes 示例。已有相同/更新 Runtime 时重复安装会检测并维修/跳过，不会与 VS IDE 冲突。`cache_hit=0` 表示将构建；成功后 Worker 自检写 `ready.json`，下次为 `cache_hit=1`。

若缺少 builder resource，确认目标 SM 对应 `nvinfer_builder_resource_smXX_10.dll` 已在 `runtime/`；若 Worker 无响应，查看 `logs/`，Client 会报告超时/崩溃而不会污染宿主 Python 进程。


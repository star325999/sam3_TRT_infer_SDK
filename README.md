# SAM3 TensorRT 双方案源码

本仓库只保留可复现源码、三份原始/生产权重、两套参考源码和最小测试数据。任何 ONNX、Engine、Wheel、ZIP、日志与编译产物都由脚本写入对应 `.artifacts/`，不会混入源码。

- [Python TensorRT 方案](python/README.md)：TensorRT Python + CuPy，适合快速验证和 Python 应用。
- [C++ 隔离 SDK 方案](cpp/README.md)：Client DLL + 独立 Worker + ctypes，适合部署到已有复杂 Python/CUDA 宿主的软件。
- [公共转换链](common/conversion)：`checkpoints_5.pt → sam3_gold_wire_r5_model_fp32.pt → vision/text/decoder ONNX`。
- [依赖锁](common/dependency_lock.json)：固定版本、下载来源和已保留资源 SHA-256。
- [最终整理报告](FINAL_REPORT.md)：实测命令、指标、清理范围和复现结论。

权重位于 `common/weights/`；官方源码和参考实现位于 `common/vendor/`；验收图片位于 `common/test_data/`。先阅读对应方案 README，再从任意目录运行其 `reproduce_all.ps1`。


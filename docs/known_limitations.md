# Known limitations

- Packaged engines are tied to TensorRT 10.16.1.11 and NVIDIA compute capability 12.0. The SDK rejects a mismatched runtime or GPU; rebuild engines for other targets.
- The host must provide the NVIDIA driver, CUDA-compatible runtime libraries, TensorRT DLLs and Python package. NVIDIA libraries are not redistributed in the wheel.
- The exact official antialiased resize uses torchvision on CPU. No PyTorch model or original checkpoint is loaded at SDK runtime.
- Engines are FP32 because FP16 was not accurate for thin wire boundaries.
- Default complex-RoPE PyTorch differs from the export-compatible real-RoPE graph as detailed in `conversion_notes.md`; therefore the default PyTorch-vs-TensorRT IoU does not reach the suggested 0.90 gate.
- Input is a uint8 OpenCV BGR array. Grayscale and BGRA arrays are accepted and normalized; arbitrary float input is rejected.

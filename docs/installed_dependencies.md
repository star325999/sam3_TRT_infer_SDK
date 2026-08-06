# Installed dependency changes

- Replaced unusable `torch 2.13.0+cu126` / `torchvision 0.28.0+cu126` with the official SAM3 recommendation `torch 2.10.0+cu128` / `torchvision 0.25.0+cu128`; the former build had no SM 12.0 kernels for the RTX 5070 Ti.
- Installed the local official `sam3-main` package in editable mode.
- Installed ONNX/TensorRT workflow packages: `onnx`, `onnxruntime-gpu`, `cupy-cuda12x`, `transformers==5.3.0`, `tokenizers`, and `tabulate`.
- Installed runtime/test/build packages: `opencv-python`, `pytest`, `build`, `einops`, `triton-windows`, `pycocotools`, and `psutil`.
- Pinned `setuptools==80.9.0` because official SAM3 currently imports the deprecated `pkg_resources` module removed by newer setuptools.
- TensorRT Python remains the supplied `10.16.1.11`; the reference project's older TensorRT 10.14 dependency was intentionally not installed.

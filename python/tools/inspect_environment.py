from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PYTHON_ROOT.parent
COMMON_ROOT = PROJECT_ROOT / "common"
TRT_ROOT = Path(os.environ.get("SAM3_TRT_ROOT", ""))
TRT_BIN = TRT_ROOT / "bin"
os.environ["PATH"] = str(TRT_BIN) + os.pathsep + os.environ.get("PATH", "")


def version(name: str) -> str:
    try:
        module = importlib.import_module(name)
        return str(getattr(module, "__version__", "installed"))
    except Exception as exc:
        return f"unavailable: {exc}"


def main() -> None:
    import cv2
    import torch

    report: dict[str, object] = {
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "conda_prefix": os.environ.get("CONDA_PREFIX"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "torch_cuda_available": torch.cuda.is_available(),
        "tensorrt": version("tensorrt"),
        "onnx": version("onnx"),
        "onnxruntime": version("onnxruntime"),
        "opencv": cv2.__version__,
        "cupy": version("cupy"),
        "cuda_path": os.environ.get("CUDA_PATH"),
        "trtexec": str(TRT_BIN / "trtexec.exe"),
        "sam3_source": str(COMMON_ROOT / "vendor" / "sam3-main"),
        "tensorrt_reference": str(COMMON_ROOT / "vendor" / "SAM3-TENSORRT-PYTHON-main"),
        "weights": [str(p) for p in sorted((COMMON_ROOT / "weights").glob("*.pt"))],
        "test_images": [str(p) for p in sorted((COMMON_ROOT / "test_data").glob("*.jpg"))],
        "path_tensorrt_cuda_entries": [p for p in os.environ.get("PATH", "").split(os.pathsep) if "cuda" in p.lower() or "tensorrt" in p.lower()],
    }
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        report["gpu"] = torch.cuda.get_device_name(0)
        report["compute_capability"] = torch.cuda.get_device_capability(0)
        report["gpu_memory_free_bytes"] = free
        report["gpu_memory_total_bytes"] = total
        x = torch.ones((16, 16), device="cuda")
        torch.cuda.synchronize()
        report["cuda_kernel_smoke_test"] = float((x @ x).sum().item()) == 4096.0
    trtexec = TRT_BIN / "trtexec.exe"
    if trtexec.is_file():
        proc = subprocess.run([str(trtexec), "--version"], capture_output=True, text=True, timeout=30)
        report["trtexec_returncode"] = proc.returncode
        report["trtexec_version_output"] = (proc.stdout + proc.stderr).strip()
    report["test_images_readable"] = all(cv2.imread(str(p)) is not None for p in (COMMON_ROOT / "test_data").glob("*.jpg"))
    report["weights_readable"] = all(os.access(p, os.R_OK) for p in (COMMON_ROOT / "weights").glob("*.pt"))
    text = json.dumps(report, indent=2, ensure_ascii=False)
    output = PYTHON_ROOT / ".artifacts" / "environment_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

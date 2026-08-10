from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path


CPP_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CPP_ROOT.parent
BUILD = CPP_ROOT / ".artifacts" / "build" / "Release"
COMMON = PROJECT_ROOT / "common"
ONNX = COMMON / ".artifacts" / "onnx"
TRT = Path(os.environ.get("SAM3_TRT_ROOT", "")).expanduser()


def copy_file(source: Path, target: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the isolated SAM3 native SDK package")
    parser.add_argument(
        "--output",
        type=Path,
        default=CPP_ROOT / ".artifacts" / "package" / "SAM3_FP32_TRT_CPP_SDK",
    )
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not (TRT / "bin" / "nvinfer_10.dll").is_file():
        raise RuntimeError("Set SAM3_TRT_ROOT to TensorRT-10.16.1.11 before packaging")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    copy_file(BUILD / "sam3_client.dll", output / "sam3_client.dll")
    copy_file(BUILD / "sam3_engine_builder.exe", output / "sam3_engine_builder.exe")
    copy_file(BUILD / "sam3_worker.exe", output / "worker" / "sam3_worker.exe")
    copy_file(CPP_ROOT / "include" / "sam3_c_api.h", output / "include" / "sam3_c_api.h")
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    shutil.copytree(CPP_ROOT / "python" / "sam3_native", output / "sam3_native", ignore=ignored)
    shutil.copytree(CPP_ROOT / "examples", output / "examples", ignore=ignored)
    for name in ("target_acceptance.py", "run_runtime_acceptance.py", "run_tiled_acceptance.py"):
        copy_file(CPP_ROOT / "tests" / name, output / "tests" / name)
    copy_file(CPP_ROOT / "README.md", output / "README.md")
    copy_file(CPP_ROOT / "DESIGN.md", output / "DESIGN.md")

    for name in ("vision-encoder.onnx", "text-encoder.onnx", "decoder.onnx", "tokenizer.json"):
        copy_file(ONNX / name, output / "models" / name)
    for name in ("41_0.jpg", "3_2d.jpg", "41_0_golden_mask.png", "acceptance_golden.npz"):
        copy_file(COMMON / "test_data" / name, output / "data" / name)

    copy_file(CPP_ROOT / "third_party" / "tokenizers-cpp" / "LICENSE", output / "licenses" / "tokenizers-cpp.txt")
    copy_file(CPP_ROOT / "third_party" / "opencv-src" / "LICENSE", output / "licenses" / "opencv.txt")
    copy_file(CPP_ROOT / "third_party" / "opencv-src" / "3rdparty" / "zlib" / "LICENSE", output / "licenses" / "zlib.txt")

    for name in ("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll", "trtexec.exe"):
        copy_file(TRT / "bin" / name, output / "worker" / name)

    def resource_order(path: Path) -> tuple[int, int | str]:
        match = re.fullmatch(r"nvinfer_builder_resource_sm(\d+)_10\.dll", path.name)
        return (0, int(match.group(1))) if match else (1, path.name)

    resources = sorted((TRT / "bin").glob("nvinfer_builder_resource_*_10.dll"), key=resource_order)
    if not resources:
        raise FileNotFoundError("TensorRT Builder Resources are missing")
    for source in resources:
        copy_file(source, output / "worker" / source.name)

    capabilities = []
    for resource in resources:
        match = re.fullmatch(r"nvinfer_builder_resource_sm(\d+)_10\.dll", resource.name)
        if match:
            encoded = int(match.group(1))
            capabilities.append([encoded // 10, encoded % 10])
    manifest = {
        "sdk_abi": 1,
        "precision": "FP32",
        "input_size": [1008, 1008],
        "tensorrt": "10.16.1.11",
        "cuda_build_toolkit": "12.8",
        "vc_runtime_required": "VC++ v14 x64 Redistributable",
        "supported_compute_capabilities": capabilities,
        "builder_resources": [item.name for item in resources],
        "contains_prebuilt_engines": False,
        "files": {},
    }
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = path.relative_to(output).as_posix()
        manifest["files"][relative] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    (output / "package_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"C++ SDK package generated: {output}")
    if args.zip:
        archive = shutil.make_archive(str(output), "zip", output.parent, output.name)
        print(f"C++ SDK ZIP generated: {archive}")


if __name__ == "__main__":
    main()

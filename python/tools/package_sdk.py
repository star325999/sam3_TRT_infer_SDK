from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


PYTHON_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PYTHON_ROOT / ".artifacts"
MODELS = ARTIFACTS / "models"
STAGE = ARTIFACTS / "wheel_stage"
DIST = ARTIFACTS / "dist"
MODEL_FILES = (
    "vision-encoder.engine",
    "text-encoder.engine",
    "decoder.engine",
    "engine_metadata.json",
    "bpe_simple_vocab_16e6.txt.gz",
)


def main() -> None:
    missing = [name for name in MODEL_FILES if not (MODELS / name).is_file()]
    if missing:
        raise RuntimeError(f"Build the Python Engines first; missing: {missing}")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    shutil.copytree(PYTHON_ROOT / "src", STAGE / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(PYTHON_ROOT / "pyproject.toml", STAGE / "pyproject.toml")
    shutil.copy2(PYTHON_ROOT / "README.md", STAGE / "README.md")
    model_target = STAGE / "src" / "sam3_sdk" / "models"
    model_target.mkdir(parents=True)
    for name in MODEL_FILES:
        shutil.copy2(MODELS / name, model_target / name)
    DIST.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(DIST)],
        cwd=STAGE,
        check=True,
    )
    wheel = max(DIST.glob("*.whl"), key=lambda path: path.stat().st_mtime)
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        required = {f"sam3_sdk/models/{name}" for name in MODEL_FILES}
        absent = required - names
        if absent:
            raise RuntimeError(f"Wheel is missing model resources: {sorted(absent)}")
    print(f"Python Wheel generated and verified: {wheel}")


if __name__ == "__main__":
    main()

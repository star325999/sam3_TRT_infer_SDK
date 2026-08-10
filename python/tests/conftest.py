import os
import sys
from pathlib import Path

import pytest

PYTHON_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PYTHON_ROOT.parent
sys.path.insert(0, str(PYTHON_ROOT / "src"))
trt_root = os.environ.get("SAM3_TRT_ROOT")
if trt_root:
    os.environ["PATH"] = str(Path(trt_root) / "bin") + os.pathsep + os.environ.get("PATH", "")


@pytest.fixture(scope="session")
def model():
    from sam3_sdk import SAM3
    return SAM3()


@pytest.fixture(scope="session")
def images():
    import cv2
    paths = [PROJECT_ROOT / "common" / "test_data" / name for name in ("3_2d.jpg", "41_0.jpg")]
    return [(path, cv2.imread(str(path))) for path in paths if cv2.imread(str(path)) is not None]

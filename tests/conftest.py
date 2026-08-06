import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["PATH"] = str(ROOT / "TensorRT-10.16.1.11" / "bin") + os.pathsep + os.environ.get("PATH", "")


@pytest.fixture(scope="session")
def model():
    from sam3_sdk import SAM3
    return SAM3()


@pytest.fixture(scope="session")
def images():
    import cv2
    paths = sorted((ROOT / "test_imgs").glob("*"))
    return [(path, cv2.imread(str(path))) for path in paths if cv2.imread(str(path)) is not None]

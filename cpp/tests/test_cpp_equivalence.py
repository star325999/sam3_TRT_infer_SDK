from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "cpp" / ".artifacts" / "build" / "Release"
sys.path.insert(0, str(ROOT / "python" / "src"))


def test_cpp_tokenizer_matches_python(tmp_path: Path) -> None:
    from sam3_sdk.tokenizer import SimpleTokenizer

    compressed = ROOT / "python" / "src" / "sam3_sdk" / "resources" / "bpe_simple_vocab_16e6.txt.gz"
    prompts = [
        "gold wire", "GOLD   wire", "金线 café 😄", "hello &amp; world",
        "it's we're I'll", "symbols: +-*/<>!", "long " * 100,
    ]
    completed = subprocess.run(
        [str(BUILD / "sam3_tokenizer_cli.exe"), str(ROOT / "common" / ".artifacts" / "onnx" / "tokenizer.json"), *prompts],
        check=True, capture_output=True, text=True, encoding="utf-8")
    actual = [[int(item) for item in line.split(",")] for line in completed.stdout.splitlines()]
    tokenizer = SimpleTokenizer(compressed, 32)
    expected = [tokenizer.encode(prompt).reshape(-1).tolist() for prompt in prompts]
    assert actual == expected


@pytest.mark.parametrize("name", ["3_2d.jpg", "41_0.jpg"])
def test_cpp_preprocessing_is_bitwise_torchvision(name: str, tmp_path: Path) -> None:
    from sam3_sdk.preprocessing import preprocess_image

    image = cv2.imread(str(ROOT / "common" / "test_data" / name), cv2.IMREAD_COLOR)
    raw = tmp_path / "image.raw"
    output = tmp_path / "tensor.f32"
    raw.write_bytes(image.tobytes())
    subprocess.run(
        [str(BUILD / "sam3_preprocess_cli.exe"), str(raw), str(image.shape[0]), str(image.shape[1]), "3",
         str(image.strides[0]), str(output)], check=True)
    actual = np.fromfile(output, np.float32).reshape(1, 3, 1008, 1008)
    expected, _ = preprocess_image(image, 1008)
    assert np.array_equal(actual, expected)

import cupy as cp
import numpy as np


def test_ten_sequential_inferences_no_growth(model, images):
    selected = images[:3]
    assert selected
    prompts = ["gold wire", "gold wire", "person"]
    used = []
    for index in range(10):
        _, image = selected[index % len(selected)]
        result = model.predict(image, prompts[index % len(prompts)])
        assert result.shape == image.shape[:2] and result.dtype == np.uint8
        free, total = cp.cuda.runtime.memGetInfo()
        used.append(total - free)
    # Fixed-shape buffers may be allocated during warmup; the latter half must plateau.
    assert max(used[5:]) - min(used[5:]) < 64 * 1024 * 1024
    assert model.vision.execution_count >= 10 and model.decoder.execution_count >= 10

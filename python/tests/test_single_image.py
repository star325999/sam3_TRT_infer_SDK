import numpy as np


def test_single_image_contract(model, images):
    _, image = images[0]
    mask = model.predict(image, "gold wire")
    assert mask.shape == image.shape[:2]
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    result = model.predict_instances(image, "gold wire")
    assert result.masks.shape == (result.count, *image.shape[:2])
    assert result.scores.shape == (result.count,)
    assert result.boxes.shape == (result.count, 4)

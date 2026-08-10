import numpy as np
import pytest

from sam3_sdk.exceptions import InvalidInputError


@pytest.mark.parametrize("image", [None, np.zeros((0, 2, 3), np.uint8), np.zeros((2, 2, 2), np.uint8), np.zeros((2, 2, 3), np.float32)])
def test_invalid_images(model, image):
    with pytest.raises(InvalidInputError):
        model.predict(image, "gold wire")


@pytest.mark.parametrize("prompt", ["", "   ", None])
def test_invalid_prompts(model, images, prompt):
    with pytest.raises(InvalidInputError):
        model.predict(images[0][1], prompt)


def test_gray_bgra_noncontiguous(model, images):
    import cv2
    image = images[0][1]
    for variant in (cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.cvtColor(image, cv2.COLOR_BGR2BGRA), image[:, ::-1]):
        mask = model.predict(variant, "gold wire")
        assert mask.shape == variant.shape[:2]

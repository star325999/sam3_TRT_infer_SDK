from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2

from .exceptions import InvalidInputError


def preprocess_image(image: np.ndarray, image_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    if not isinstance(image, np.ndarray):
        raise InvalidInputError("image must be an OpenCV BGR numpy.ndarray")
    if image.dtype != np.uint8:
        raise InvalidInputError(f"image dtype must be uint8, got {image.dtype}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise InvalidInputError(f"image shape must be HxW, HxWx3, or HxWx4; got {image.shape}")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise InvalidInputError("image dimensions must be non-zero")
    height, width = image.shape[:2]
    rgb = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
    # Use the exact official uint8-tensor resize/antialias path. Even Pillow's
    # very close approximation changes the IoU of one-pixel wire boundaries.
    source = v2.functional.to_image(Image.fromarray(rgb))
    tensor = v2.Resize((image_size, image_size))(source)
    tensor = v2.ToDtype(torch.float32, scale=True)(tensor)
    tensor = v2.Normalize([0.5] * 3, [0.5] * 3)(tensor)
    return np.ascontiguousarray(tensor.numpy()[None]), (height, width)

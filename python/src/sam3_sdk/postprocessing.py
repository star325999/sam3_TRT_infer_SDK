from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PredictionResult:
    masks: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray
    instance_map: np.ndarray
    count: int
    union_mask: np.ndarray


def _sigmoid(value):
    value = np.asarray(value, dtype=np.float32)
    value = np.clip(value, -80.0, 80.0)
    return 1.0 / (1.0 + np.exp(-value))


def postprocess(boxes, logits, presence, mask_logits, output_size, score_threshold, mask_threshold):
    height, width = output_size
    scores = _sigmoid(logits[0, :, 0]) * _sigmoid(presence[0, 0])
    keep = np.flatnonzero(scores > score_threshold)
    if not len(keep):
        return PredictionResult(np.empty((0, height, width), np.uint8), np.empty(0, np.float32),
                                np.empty((0, 4), np.float32), np.zeros((height, width), np.uint16),
                                0, np.zeros((height, width), np.uint8))
    masks = []
    for index in keep:
        resized = cv2.resize(mask_logits[0, index].astype(np.float32, copy=False),
                             (width, height), interpolation=cv2.INTER_LINEAR)
        masks.append((_sigmoid(resized) > mask_threshold).astype(np.uint8) * 255)
    masks = np.stack(masks)
    selected_boxes = boxes[0, keep].astype(np.float32).copy()
    cx, cy, bw, bh = selected_boxes.T.copy()
    selected_boxes[:, 0] = (cx - bw / 2) * width
    selected_boxes[:, 1] = (cy - bh / 2) * height
    selected_boxes[:, 2] = (cx + bw / 2) * width
    selected_boxes[:, 3] = (cy + bh / 2) * height
    selected_boxes[:, [0, 2]] = np.clip(selected_boxes[:, [0, 2]], 0, width)
    selected_boxes[:, [1, 3]] = np.clip(selected_boxes[:, [1, 3]], 0, height)
    instance_map = np.zeros((height, width), np.uint16)
    order = np.argsort(scores[keep])
    for label, item in enumerate(order, start=1):
        instance_map[masks[item] != 0] = label
    union = (np.any(masks != 0, axis=0).astype(np.uint8) * 255)
    return PredictionResult(masks, scores[keep].astype(np.float32), selected_boxes, instance_map,
                            len(keep), union)

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sam3_native.sdk import SAM3, _validate_tiling
from target_acceptance import match_instances, minimum_cost_assignment


def bare_model():
    model = SAM3.__new__(SAM3)
    model._handle = None
    return model


def test_closed_handle_rejected():
    with pytest.raises(RuntimeError, match="closed"):
        bare_model().predict(np.zeros((1, 1, 3), np.uint8), "gold wire")


def test_result_dataclasses_import():
    from sam3_native import Instance, PredictionResult
    assert Instance and PredictionResult


def test_hungarian_assignment_finds_global_minimum():
    cost = np.asarray([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    assert minimum_cost_assignment(cost).tolist() == [1, 0, 2]


def test_target_acceptance_matches_reordered_instances_by_box():
    golden = np.asarray([
        [0.0, 0.0, 10.0, 10.0],
        [20.0, 20.0, 30.0, 30.0],
        [40.0, 40.0, 50.0, 50.0],
    ], np.float32)
    expected = np.asarray([2, 0, 1])
    assignment, iou = match_instances(golden[expected], golden)
    assert np.array_equal(assignment, expected)
    assert np.array_equal(iou, np.ones(3))


def test_tiling_validation_and_count_limit():
    assert _validate_tiling(5200, 5119, 1024, 0.1) == (1024, 0.1)
    assert _validate_tiling(32, 32, None, float("nan")) is None
    for tile_size in (0, -1, True, 1.5):
        with pytest.raises((TypeError, ValueError)):
            _validate_tiling(100, 100, tile_size, 0.1)
    for overlap in (-0.1, 1.0, float("nan"), True):
        with pytest.raises((TypeError, ValueError)):
            _validate_tiling(100, 100, 32, overlap)
    with pytest.raises(ValueError, match="4096"):
        _validate_tiling(10000, 10000, 16, 0.1)

from __future__ import annotations

import argparse
import ctypes as C
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil


def expect(exception, function, text: str) -> None:
    try:
        function()
    except exception:
        return
    raise AssertionError(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.path.insert(0, str(package))
    from sam3_native import SAM3, SAM3Error

    source = cv2.imread(str(package / "data" / "41_0.jpg"), cv2.IMREAD_COLOR)
    assert source is not None
    sample = cv2.resize(source, (256, 256), interpolation=cv2.INTER_AREA)

    # A one millisecond deadline must cancel initialization and terminate its Worker.
    try:
        SAM3(package, timeout_seconds=0.001)
    except SAM3Error as error:
        assert error.status == 6, error
    else:
        raise AssertionError("one millisecond initialization unexpectedly succeeded")

    model = SAM3(package, timeout_seconds=300)
    try:
        result = model.predict(source, "gold wire")
        assert result.mask.dtype == np.uint8 and result.mask.shape == source.shape[:2]
        assert len(result.instances) == 13
        scores = [item.score for item in result.instances]
        assert scores == sorted(scores, reverse=True)
        for expected_id, instance in enumerate(result.instances, 1):
            assert instance.id == expected_id
            x1, y1, x2, y2 = instance.box
            assert 0 <= x1 <= x2 <= source.shape[1] and 0 <= y1 <= y2 <= source.shape[0]
            for contour in instance.contours:
                assert contour.dtype == np.int32 and contour.ndim == 2 and contour.shape[1] == 2
                assert np.all((0 <= contour[:, 0]) & (contour[:, 0] < source.shape[1]))
                assert np.all((0 <= contour[:, 1]) & (contour[:, 1] < source.shape[0]))

        bgr = model.predict(sample, "gold wire").mask
        bgra = model.predict(cv2.cvtColor(sample, cv2.COLOR_BGR2BGRA), "gold wire").mask
        non_contiguous = model.predict(np.asfortranarray(sample), "gold wire").mask
        gray = model.predict(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY), "gold wire").mask
        assert np.array_equal(bgr, bgra) and np.array_equal(bgr, non_contiguous)
        assert gray.shape == bgr.shape

        tiled = model.predict(sample, "gold wire", 128, 0.1)
        assert tiled.mask.shape == sample.shape[:2] and tiled.mask.dtype == np.uint8
        assert all(item.id == index for index, item in enumerate(tiled.instances, 1))
        assert all(tiled.instances[index].score >= tiled.instances[index + 1].score
                   for index in range(len(tiled.instances) - 1))
        tiled_bgra = model.predict(cv2.cvtColor(sample, cv2.COLOR_BGR2BGRA), "gold wire", 128, 0.1)
        tiled_non_contiguous = model.predict(np.asfortranarray(sample), "gold wire", 128, 0.1)
        tiled_gray = model.predict(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY), "gold wire", 128, 0.1)
        assert np.array_equal(tiled.mask, tiled_bgra.mask)
        assert np.array_equal(tiled.mask, tiled_non_contiguous.mask)
        assert tiled_gray.mask.shape == tiled.mask.shape
        assert model.predict(sample[:64, :64], "gold wire", 128).mask.shape == (64, 64)
        assert model.predict(sample[:64], "gold wire", 128).mask.shape == (64, 256)

        for prompt in ("金线 café 😀", "hello &amp; world", "long " * 100):
            value = model.predict(sample[:64, :64], prompt)
            assert value.mask.shape == (64, 64)

        expect(ValueError, lambda: model.predict(source, ""), "empty prompt accepted")
        expect(ValueError, lambda: model.predict(np.zeros((0, 3, 3), np.uint8), "gold wire"), "zero image accepted")
        expect(TypeError, lambda: model.predict(source.astype(np.float32), "gold wire"), "float image accepted")
        expect(ValueError, lambda: model.predict(np.zeros((2, 2, 2), np.uint8), "gold wire"), "two-channel image accepted")
        expect(ValueError, lambda: model.predict(sample, "gold wire", 0), "zero tile size accepted")
        expect(ValueError, lambda: model.predict(sample, "gold wire", 64, 1.0), "invalid overlap accepted")
        expect(TypeError, lambda: model.predict(sample, "gold wire", 64.5), "non-integer tile size accepted")

        # A second active model for the same GPU is rejected before engine loading.
        try:
            SAM3(package, timeout_seconds=30)
        except SAM3Error as error:
            assert error.status == 8, error
        else:
            raise AssertionError("second GPU handle unexpectedly succeeded")

        # Exercise native result double-destroy without dereferencing freed memory.
        native_result = C.c_void_p()
        contiguous = np.ascontiguousarray(sample)
        status = model._dll.sam3_predict(
            model._handle, contiguous.ctypes.data_as(C.POINTER(C.c_uint8)), 256, 256, 3,
            contiguous.strides[0], b"gold wire", C.byref(native_result))
        assert status == 0 and native_result.value
        assert model._dll.sam3_result_destroy(native_result) == 0
        assert model._dll.sam3_result_destroy(native_result) == 0
        stale_handle = C.c_void_p(model._handle.value)
    finally:
        model.close()
    output = C.c_void_p()
    status = model._dll.sam3_predict(stale_handle, sample.ctypes.data_as(C.POINTER(C.c_uint8)), 256, 256, 3,
                                     sample.strides[0], b"gold wire", C.byref(output))
    assert status == 14
    model.close()  # repeated destroy from Python is a no-op.

    # Killing the exact child Worker must turn the next call into WORKER_DIED, not a hang.
    crashed = SAM3(package, timeout_seconds=30)
    children = [child for child in psutil.Process(os.getpid()).children() if child.name().lower() == "sam3_worker.exe"]
    assert len(children) == 1, children
    children[0].kill(); children[0].wait(10)
    try:
        crashed.predict(sample, "gold wire")
    except SAM3Error as error:
        assert error.status == 5, error
    else:
        raise AssertionError("predict unexpectedly succeeded after Worker crash")
    finally:
        crashed.close()

    print("native runtime acceptance: PASS")


if __name__ == "__main__":
    main()

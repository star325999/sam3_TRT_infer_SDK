from __future__ import annotations

import ctypes as C
import math
import numbers
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


class SAM3Error(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"SAM3 error {status}: {message}")
        self.status = status


class _CreateOptions(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("abi_version", C.c_uint32),
        ("package_root", C.c_wchar_p), ("device_id", C.c_int32),
        ("score_threshold", C.c_float), ("mask_threshold", C.c_float),
        ("timeout_ms", C.c_uint32),
    ]


class _NativeInstance(C.Structure):
    _fields_ = [
        ("id", C.c_uint32), ("score", C.c_float),
        ("x1", C.c_float), ("y1", C.c_float),
        ("x2", C.c_float), ("y2", C.c_float),
        ("first_contour", C.c_uint32), ("contour_count", C.c_uint32),
    ]


class _NativeContour(C.Structure):
    _fields_ = [("first_point", C.c_uint32), ("point_count", C.c_uint32)]


class _Point(C.Structure):
    _fields_ = [("x", C.c_int32), ("y", C.c_int32)]


class _PredictOptions(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32), ("tile_size", C.c_int32),
        ("overlap", C.c_float), ("reserved", C.c_uint32),
    ]


@dataclass(frozen=True)
class Instance:
    id: int
    score: float
    box: np.ndarray
    contours: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class PredictionResult:
    mask: np.ndarray
    instances: tuple[Instance, ...]


def _configure(dll: C.CDLL) -> None:
    handle = C.c_void_p
    result = C.c_void_p
    dll.sam3_get_abi_version.argtypes = []
    dll.sam3_get_abi_version.restype = C.c_uint32
    dll.sam3_create.argtypes = [C.POINTER(_CreateOptions), C.POINTER(handle)]
    dll.sam3_create.restype = C.c_int32
    dll.sam3_predict.argtypes = [handle, C.POINTER(C.c_uint8), C.c_int32, C.c_int32, C.c_int32,
                                 C.c_int64, C.c_char_p, C.POINTER(result)]
    dll.sam3_predict.restype = C.c_int32
    try:
        predict_ex = dll.sam3_predict_ex
    except AttributeError:
        predict_ex = None
    if predict_ex is not None:
        predict_ex.argtypes = [handle, C.POINTER(C.c_uint8), C.c_int32, C.c_int32, C.c_int32,
                               C.c_int64, C.c_char_p, C.POINTER(_PredictOptions), C.POINTER(result)]
        predict_ex.restype = C.c_int32
    dll.sam3_result_get_mask.argtypes = [result, C.POINTER(C.POINTER(C.c_uint8)), C.POINTER(C.c_int32),
                                         C.POINTER(C.c_int32), C.POINTER(C.c_int64)]
    dll.sam3_result_get_mask.restype = C.c_int32
    dll.sam3_result_get_instances.argtypes = [result, C.POINTER(C.POINTER(_NativeInstance)), C.POINTER(C.c_uint32)]
    dll.sam3_result_get_instances.restype = C.c_int32
    dll.sam3_result_get_contours.argtypes = [result, C.POINTER(C.POINTER(_NativeContour)), C.POINTER(C.c_uint32)]
    dll.sam3_result_get_contours.restype = C.c_int32
    dll.sam3_result_get_points.argtypes = [result, C.POINTER(C.POINTER(_Point)), C.POINTER(C.c_uint32)]
    dll.sam3_result_get_points.restype = C.c_int32
    dll.sam3_result_destroy.argtypes = [result]
    dll.sam3_result_destroy.restype = C.c_int32
    dll.sam3_destroy.argtypes = [handle]
    dll.sam3_destroy.restype = C.c_int32
    dll.sam3_get_last_error.argtypes = [handle, C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
    dll.sam3_get_last_error.restype = C.c_int32


def _validate_tiling(height: int, width: int, tile_size, overlap):
    if tile_size is None:
        return None
    if isinstance(tile_size, bool) or not isinstance(tile_size, numbers.Integral):
        raise TypeError("tile_size must be a positive integer or None")
    tile_size = int(tile_size)
    if tile_size <= 0 or tile_size > 0x7FFFFFFF:
        raise ValueError("tile_size must be in [1, 2147483647]")
    if isinstance(overlap, bool) or not isinstance(overlap, numbers.Real):
        raise TypeError("overlap must be a finite real number in [0,1)")
    overlap = float(overlap)
    if not math.isfinite(overlap) or overlap < 0.0 or overlap >= 1.0:
        raise ValueError("overlap must be a finite real number in [0,1)")
    overlap_pixels = math.floor(tile_size * overlap + 0.5)
    stride = tile_size - overlap_pixels
    if stride <= 0:
        raise ValueError("tile overlap leaves a zero-pixel stride")

    def axis_count(length: int) -> int:
        return 1 if length <= tile_size else math.ceil((length - tile_size) / stride) + 1

    if axis_count(height) * axis_count(width) > 4096:
        raise ValueError("sliding-window request exceeds the 4096-tile limit")
    return tile_size, overlap


class SAM3:
    """Opaque client handle backed by one isolated C++ Worker process."""

    def __init__(self, package_root: str | os.PathLike | None = None, *, device_id: int = 0,
                 score_threshold: float = 0.5, mask_threshold: float = 0.5,
        timeout_seconds: float = 7200.0):
        if package_root is None:
            module_path = Path(__file__).resolve()
            candidates = (module_path.parent.parent, module_path.parents[2])
            package_root = next((item for item in candidates if (item / "sam3_client.dll").is_file()), candidates[0])
        self.package_root = Path(package_root).resolve()
        if os.name != "nt" or C.sizeof(C.c_void_p) != 8:
            raise RuntimeError("sam3_native requires 64-bit Windows Python")
        dll_path = self.package_root / "sam3_client.dll"
        if not dll_path.is_file():
            raise FileNotFoundError(f"SAM3 client DLL not found: {dll_path}")
        # CDLL uses cdecl and releases the GIL while native predict waits for the Worker.
        self._dll = C.CDLL(str(dll_path))
        _configure(self._dll)
        if self._dll.sam3_get_abi_version() != 1:
            raise RuntimeError("sam3_client.dll ABI version is not supported")
        options = _CreateOptions(C.sizeof(_CreateOptions), 1, str(self.package_root), int(device_id),
                                 float(score_threshold), float(mask_threshold),
                                 max(1, min(round(timeout_seconds * 1000), 0xFFFFFFFF)))
        self._handle = C.c_void_p()
        status = self._dll.sam3_create(C.byref(options), C.byref(self._handle))
        if status:
            raise SAM3Error(status, self._last_error(None))

    def _last_error(self, handle=None) -> str:
        required = C.c_size_t()
        native_handle = self._handle if handle is None and hasattr(self, "_handle") else handle
        self._dll.sam3_get_last_error(native_handle, None, 0, C.byref(required))
        buffer = C.create_string_buffer(max(1, required.value))
        self._dll.sam3_get_last_error(native_handle, buffer, len(buffer), None)
        return buffer.value.decode("utf-8", "replace") or "unknown native error"

    def _check_open(self) -> None:
        if not getattr(self, "_handle", None) or not self._handle.value:
            raise RuntimeError("SAM3 handle is closed")

    def predict(self, image: np.ndarray, prompt: str, tile_size=None, overlap: float = 0.1) -> PredictionResult:
        self._check_open()
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy ndarray")
        if image.dtype != np.uint8:
            raise TypeError(f"image dtype must be uint8, got {image.dtype}")
        if image.ndim == 2:
            height, width = image.shape
            channels = 1
        elif image.ndim == 3 and image.shape[2] in (3, 4):
            height, width, channels = image.shape
        else:
            raise ValueError(f"image shape must be HxW, HxWx3 or HxWx4, got {image.shape}")
        if height <= 0 or width <= 0:
            raise ValueError("image dimensions must be non-zero")
        tiling = _validate_tiling(height, width, tile_size, overlap)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        encoded = prompt.encode("utf-8", "strict")
        contiguous = np.ascontiguousarray(image)
        native_result = C.c_void_p()
        image_pointer = contiguous.ctypes.data_as(C.POINTER(C.c_uint8))
        if tiling is not None and (height > tiling[0] or width > tiling[0]):
            try:
                predict_ex = self._dll.sam3_predict_ex
            except AttributeError as exception:
                raise RuntimeError("sam3_client.dll does not support sliding-window inference") from exception
            options = _PredictOptions(C.sizeof(_PredictOptions), tiling[0], tiling[1], 0)
            status = predict_ex(self._handle, image_pointer, height, width, channels, contiguous.strides[0],
                                encoded, C.byref(options), C.byref(native_result))
        else:
            status = self._dll.sam3_predict(
                self._handle, image_pointer, height, width, channels,
                contiguous.strides[0], encoded, C.byref(native_result))
        if status:
            raise SAM3Error(status, self._last_error())
        try:
            return self._copy_result(native_result)
        finally:
            self._dll.sam3_result_destroy(native_result)

    def _copy_result(self, native_result: C.c_void_p) -> PredictionResult:
        mask_ptr = C.POINTER(C.c_uint8)()
        height = C.c_int32(); width = C.c_int32(); stride = C.c_int64()
        status = self._dll.sam3_result_get_mask(native_result, C.byref(mask_ptr), C.byref(height),
                                                 C.byref(width), C.byref(stride))
        if status:
            raise SAM3Error(status, "could not query native mask")
        flat = np.ctypeslib.as_array(mask_ptr, shape=(height.value * stride.value,))
        mask = np.ndarray((height.value, width.value), dtype=np.uint8, buffer=flat,
                          strides=(stride.value, 1)).copy()

        instance_ptr = C.POINTER(_NativeInstance)(); instance_count = C.c_uint32()
        contour_ptr = C.POINTER(_NativeContour)(); contour_count = C.c_uint32()
        point_ptr = C.POINTER(_Point)(); point_count = C.c_uint32()
        for function, pointer, count in (
            (self._dll.sam3_result_get_instances, C.byref(instance_ptr), C.byref(instance_count)),
            (self._dll.sam3_result_get_contours, C.byref(contour_ptr), C.byref(contour_count)),
            (self._dll.sam3_result_get_points, C.byref(point_ptr), C.byref(point_count)),
        ):
            status = function(native_result, pointer, count)
            if status:
                raise SAM3Error(status, "could not query native result table")

        instances = []
        for index in range(instance_count.value):
            item = instance_ptr[index]
            contours = []
            for contour_index in range(item.first_contour, item.first_contour + item.contour_count):
                contour = contour_ptr[contour_index]
                points = np.empty((contour.point_count, 2), dtype=np.int32)
                for point_index in range(contour.point_count):
                    point = point_ptr[contour.first_point + point_index]
                    points[point_index] = (point.x, point.y)
                contours.append(points)
            instances.append(Instance(int(item.id), float(item.score),
                                      np.array([item.x1, item.y1, item.x2, item.y2], np.float32),
                                      tuple(contours)))
        return PredictionResult(mask=mask, instances=tuple(instances))

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and handle.value:
            self._dll.sam3_destroy(handle)
            handle.value = None

    def __enter__(self) -> "SAM3":
        self._check_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

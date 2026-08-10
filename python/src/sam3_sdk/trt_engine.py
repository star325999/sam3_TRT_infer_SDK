from __future__ import annotations

from pathlib import Path

import cupy as cp
import numpy as np
import tensorrt as trt

from .exceptions import SAM3Error


class TensorRTEngine:
    """Persistent TensorRT 10 engine/context with shape-keyed CUDA buffers."""

    def __init__(self, path: str | Path, stream: cp.cuda.Stream, create_context: bool = True):
        self.path = Path(path)
        self.stream = stream
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        try:
            payload = self.path.read_bytes()
        except OSError as exc:
            raise SAM3Error(f"cannot read TensorRT engine {self.path}: {exc}") from exc
        self.engine = self.runtime.deserialize_cuda_engine(payload)
        if self.engine is None:
            raise SAM3Error(f"TensorRT could not deserialize {self.path}")
        self.context_device_memory_size = int(self.engine.device_memory_size_v2)
        self.context = None
        self._external_device_memory = None
        if create_context:
            self.initialize_context()
        self.inputs = []
        self.outputs = []
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            target = self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
            target.append(name)
        self._buffers = {}
        self._input_buffers = {}
        self.execution_count = 0

    def initialize_context(self, external_device_memory=None, size: int | None = None):
        """Create the context, optionally using caller-owned shared CUDA memory."""
        if self.context is not None:
            raise SAM3Error(f"execution context already exists for {self.path.name}")
        if external_device_memory is None:
            self.context = self.engine.create_execution_context()
        else:
            self.context = self.engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED
            )
            if self.context is not None:
                pointer = int(external_device_memory.ptr)
                provided = int(size if size is not None else external_device_memory.mem.size)
                if pointer % 256:
                    raise SAM3Error(f"external context memory is not 256-byte aligned: {pointer}")
                if provided < self.context_device_memory_size:
                    raise SAM3Error(
                        f"external context memory for {self.path.name} is too small: "
                        f"need {self.context_device_memory_size}, got {provided}"
                    )
                self.context.set_device_memory(pointer, provided)
                # Retain the allocation for the complete context lifetime.
                self._external_device_memory = external_device_memory
        if self.context is None:
            raise SAM3Error(f"TensorRT could not create an execution context for {self.path}")

    def _dtype(self, name):
        return np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))

    def infer(self, inputs: dict[str, np.ndarray | cp.ndarray]) -> dict[str, cp.ndarray]:
        if self.context is None:
            raise SAM3Error(f"execution context is not initialized for {self.path.name}")
        missing = set(self.inputs) - set(inputs)
        extra = set(inputs) - set(self.inputs)
        if missing or extra:
            raise SAM3Error(f"{self.path.name} input mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        device_inputs = {}
        with self.stream:
            for name in self.inputs:
                source = inputs[name]
                dtype = self._dtype(name)
                if isinstance(source, np.ndarray):
                    host = np.ascontiguousarray(source, dtype=dtype)
                    key = (name, host.shape, dtype.str)
                    value = self._input_buffers.get(key)
                    if value is None:
                        value = cp.empty(host.shape, dtype=dtype)
                        self._input_buffers[key] = value
                    cp.cuda.runtime.memcpyAsync(value.data.ptr, host.ctypes.data, host.nbytes,
                                                cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
                else:
                    value = cp.asarray(source, dtype=dtype, order="C")
                    if not value.flags.c_contiguous:
                        value = cp.ascontiguousarray(value)
                if not self.context.set_input_shape(name, tuple(value.shape)):
                    raise SAM3Error(f"invalid shape for {name}: {tuple(value.shape)}")
                device_inputs[name] = value
                self.context.set_tensor_address(name, int(value.data.ptr))
            outputs = {}
            for name in self.outputs:
                shape = tuple(self.context.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    raise SAM3Error(f"unresolved output shape for {name}: {shape}")
                key = (name, shape, self._dtype(name).str)
                output = self._buffers.get(key)
                if output is None:
                    output = cp.empty(shape, dtype=self._dtype(name))
                    self._buffers[key] = output
                outputs[name] = output
                self.context.set_tensor_address(name, int(output.data.ptr))
            if not self.context.execute_async_v3(self.stream.ptr):
                raise SAM3Error(f"TensorRT execution failed for {self.path.name}")
        self.execution_count += 1
        return outputs

    def synchronize(self):
        self.stream.synchronize()

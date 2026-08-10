from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cupy as cp
import numpy as np
import tensorrt as trt

from .config import SAM3Config
from .exceptions import InvalidInputError, ModelCompatibilityError, SAM3Error
from .postprocessing import PredictionResult, postprocess
from .preprocessing import preprocess_image
from .tokenizer import SimpleTokenizer
from .trt_engine import TensorRTEngine


class SAM3:
    def __init__(self, model_dir=None, config: SAM3Config | None = None):
        self.config = config or SAM3Config()
        if model_dir is not None:
            self.model_dir = Path(model_dir)
        elif os.environ.get("SAM3_MODEL_DIR"):
            self.model_dir = Path(os.environ["SAM3_MODEL_DIR"])
        else:
            packaged = Path(__file__).parent / "models"
            development = Path(__file__).resolve().parents[2] / ".artifacts" / "models"
            self.model_dir = packaged if packaged.is_dir() else development
        metadata_path = self.model_dir / "engine_metadata.json"
        try:
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SAM3Error(f"cannot load engine metadata {metadata_path}: {exc}") from exc
        built_version = str(self.metadata.get("tensorrt", ""))
        if built_version != trt.__version__:
            raise ModelCompatibilityError(f"engines require TensorRT {built_version}, installed version is {trt.__version__}")
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise ModelCompatibilityError("no CUDA GPU is available")
        properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        current_cc = [int(properties["major"]), int(properties["minor"])]
        if current_cc != self.metadata.get("compute_capability"):
            raise ModelCompatibilityError(f"engines were built for compute capability {self.metadata.get('compute_capability')}, current GPU is {current_cc}")
        required = ["vision-encoder.engine", "text-encoder.engine", "decoder.engine", "bpe_simple_vocab_16e6.txt.gz"]
        absent = [name for name in required if not (self.model_dir / name).is_file()]
        if absent:
            raise SAM3Error(f"missing model files in {self.model_dir}: {absent}")
        self.stream = cp.cuda.Stream(non_blocking=True)
        # Deserialize all engines first, then let their sequential contexts reuse
        # one caller-owned activation/workspace allocation. We execute them on the
        # same stream and never concurrently, so max(size) is sufficient instead
        # of the previous sum(size).
        self.vision = TensorRTEngine(self.model_dir / required[0], self.stream, create_context=False)
        self.text = TensorRTEngine(self.model_dir / required[1], self.stream, create_context=False)
        self.decoder = TensorRTEngine(self.model_dir / required[2], self.stream, create_context=False)
        engines = (self.vision, self.text, self.decoder)
        self.context_memory_sizes = {
            engine.path.name: engine.context_device_memory_size for engine in engines
        }
        self.shared_context_memory_size = max(self.context_memory_sizes.values())
        self._shared_context_memory = cp.cuda.alloc(self.shared_context_memory_size)
        for engine in engines:
            engine.initialize_context(self._shared_context_memory, self.shared_context_memory_size)
        self.tokenizer = SimpleTokenizer(self.model_dir / required[3], self.config.context_length)
        self._prompt_cache = {}
        self.last_timings = {}

    def _encode_text(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise InvalidInputError("prompt must be a non-empty string")
        cached = self._prompt_cache.get(prompt)
        if cached is None:
            cached = self.text.infer({"input_ids": self.tokenizer.encode(prompt)})
            owned = {}
            for name, value in cached.items():
                clone = cp.empty(value.shape, dtype=value.dtype)
                cp.cuda.runtime.memcpyAsync(clone.data.ptr, value.data.ptr, value.nbytes,
                                            cp.cuda.runtime.memcpyDeviceToDevice, self.stream.ptr)
                owned[name] = clone
            self.stream.synchronize()
            cached = owned
            self._prompt_cache[prompt] = cached
        return cached

    def predict_instances(self, image: np.ndarray, prompt: str) -> PredictionResult:
        started = time.perf_counter()
        pixels, original_size = preprocess_image(image, self.config.image_size)
        preprocessed = time.perf_counter()
        vision = self.vision.infer({"images": pixels})
        self.stream.synchronize()
        vision_done = time.perf_counter()
        text_count = self.text.execution_count
        text = self._encode_text(prompt)
        text_done = time.perf_counter()
        decoded = self.decoder.infer({
            "fpn_feat_0": vision["fpn_feat_0"], "fpn_feat_1": vision["fpn_feat_1"],
            "fpn_feat_2": vision["fpn_feat_2"], "fpn_pos_2": vision["fpn_pos_2"],
            "language_features": text["language_features"], "language_mask": text["language_mask"],
        })
        self.stream.synchronize()
        decoder_done = time.perf_counter()
        host = {name: cp.asnumpy(value) for name, value in decoded.items()}
        result = postprocess(host["pred_boxes"], host["pred_logits"], host["presence_logits"],
                             host["pred_masks"], original_size, self.config.score_threshold,
                             self.config.mask_threshold)
        finished = time.perf_counter()
        self.last_timings = {
            "preprocess_seconds": preprocessed - started,
            "vision_seconds": vision_done - preprocessed,
            "text_seconds": text_done - vision_done if self.text.execution_count > text_count else 0.0,
            "decoder_seconds": decoder_done - text_done,
            "postprocess_seconds": finished - decoder_done,
            "total_seconds": finished - started,
        }
        return result

    def predict(self, image: np.ndarray, prompt: str) -> np.ndarray:
        return self.predict_instances(image, prompt).union_mask

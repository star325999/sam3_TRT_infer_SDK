# Final report

## 1. Identified resources

- Official source: `sam3-main`, Git commit `1707dd69c0430aff00b91cfddecf927c785d169c`.
- TensorRT reference: `SAM3-TENSORRT-PYTHON-main`, same recorded commit hash. It targets the Hugging Face SAM3 layout and was used for architecture/runtime guidance, not weight remapping.
- Official checkpoint: `sam3.pt` (unchanged).
- Fine-tuned checkpoint: `checkpoints_5.pt`, key `model`, strict load with zero missing/unexpected keys (unchanged).
- Test images: seven readable images under `test_imgs/`.
- TensorRT distribution: `TensorRT-10.16.1.11`.

No official/reference source or original checkpoint was overwritten.

## 2. Environment and dependency changes

Python 3.11.15, PyTorch 2.10.0+cu128, torchvision 0.25.0+cu128, CUDA available on NVIDIA GeForce RTX 5070 Ti (CC 12.0), TensorRT 10.16.1.11, ONNX 1.22.0, ONNX Runtime GPU 1.28.0, CuPy 13.6.0 and OpenCV 4.11.0. The original torch build lacked sm_120 kernels and was replaced with a CUDA 12.8 build. Full changes are in `docs/installed_dependencies.md`; the machine report is `environment_report.txt`.

## 3. PyTorch baseline

The official model loaded the fine-tune strictly and ran `test_imgs/1_2d.jpg` with prompt `gold wire` on CUDA. It returned one instance, score 0.53125, 16,084 foreground pixels, total model inference 0.35766 s, and peak PyTorch VRAM 5,754,354,176 bytes. Raw outputs, mask, instance map and overlay are under `outputs/pytorch/`.

## 4. ONNX structure and validation

Opset 20 files:

| File | Inputs | Outputs |
|---|---|---|
| `vision-encoder.onnx` | images `[1,3,1008,1008]` float32 | three FPN features and three position tensors |
| `text-encoder.onnx` | input_ids `[1,32]` int64 | language_features, language_mask, language_embeds |
| `decoder.onnx` | FPN 0/1/2, position 2, language features/mask | boxes `[1,200,4]`, logits `[1,200,1]`, presence `[1,1]`, masks `[1,200,288,288]` |

All files pass `onnx.checker`; all execute using ONNX Runtime CUDA with finite outputs. ONNX vs the exact export-compatible official PyTorch graph has 0.986848 Mask IoU. Metadata is `outputs/onnx/onnx_metadata.json`.

## 5. TensorRT engines

All engines were built and immediately deserialized with TensorRT 10.16.1.11 on CC 12.0:

| Engine | Precision | Bytes |
|---|---:|---:|
| `vision-encoder.engine` | FP32 | 1,822,446,580 |
| `text-encoder.engine` | FP32 | 1,414,327,132 |
| `decoder.engine` | FP32 | 118,852,580 |

Inputs/outputs and exact build commands are in `sam3_sdk/models/engine_metadata.json`; complete logs are in `outputs/logs/`. FP16 was actually built and rejected after real inference because vision FPN mean error reached 2.545 and decoder mask-logit max error reached 42.69.

## 6. Backend comparison

For the same image/prompt:

| Comparison | Mask IoU | Foreground pixels |
|---|---:|---:|
| export-compatible PyTorch vs ONNX | 0.986848 | not separately saved / 12,804 |
| ONNX vs TensorRT | 0.948861 | 12,804 / 12,615 |
| default complex-RoPE PyTorch vs ONNX | 0.732414 | 16,084 / 12,804 |
| default complex-RoPE PyTorch vs TensorRT | 0.760351 | 16,084 / 12,615 |

TensorRT returned one non-empty instance, score 0.518813. Visual comparisons and exact metrics are under `outputs/comparisons/`.

## 7. Performance and stability

Warmed TensorRT timing on the 9314 x 8527 image: preprocessing 0.294 s, vision 0.253 s, cached text 0 s, decoder 0.043 s, postprocessing 0.452 s, total 1.041 s. Initialization was 1.56 s. Loaded-engine GPU use was approximately 10.29 GB.

Ten sequential inferences across three differently sized images and two prompts passed. Warm average was 1.039 s, P50 1.078 s, P95 1.618 s. Vision/decoder executed 10 times, text executed only twice due to prompt caching, and GPU usage changed by 0 bytes over the latter five iterations. `pytest` result: 13 passed.

## 8. SDK and packaging

```python
from sam3_sdk import SAM3
model = SAM3()
mask = model.predict(image, "gold wire")
```

The SDK returns an original-size 0/255 `uint8` union mask. `predict_instances()` returns masks, scores, xyxy boxes, instance map, count and union mask. Engines, contexts, stream and buffers are persistent.

Generated wheel: `dist/sam3_tensorrt_sdk-1.0.0-cp311-cp311-win_amd64.whl` (3,107,866,472 bytes). It was installed with `--no-deps --target` into a system temporary directory outside the project. From that external working directory, the installed module initialized all engines and inferred the real image, returning shape `[8527,9314]`, dtype `uint8`, 12,615 foreground pixels. Evidence is `outputs/tensorrt/external_install_test.json`.

## 9. Known limitation / unmet acceptance item

The default official PyTorch graph uses `view_as_complex` for vision RoPE; ONNX/TensorRT do not support this key complex operator. Meta's provided real-valued equivalent was used for export. On this one-pixel thin-wire fine-tune, kernel-level numerical differences are amplified: direct official-model complex-vs-real A/B IoU is 0.699826. Four ONNX-compatible arithmetic orderings were tested and all produced the same real-path result. Thus the default PyTorch-vs-TensorRT suggested IoU of 0.90 is not met, although conversion consistency (PyTorch export graph→ONNX→TensorRT) is high and the TensorRT output is finite/non-empty. See `docs/conversion_notes.md`.

Resolving this remaining item requires a TensorRT plugin implementing the exact complex RoPE kernel/numerical behavior, or retraining/calibrating the fine-tune to be robust to the real-valued export path. Neither exists in the supplied sources.

## 10. Reproduction

From the repository root in the `sam3` Conda environment, with TensorRT `bin` on `PATH`:

```powershell
conda run -n sam3 --no-capture-output python scripts/inspect_environment.py
conda run -n sam3 --no-capture-output python scripts/run_pytorch_baseline.py
conda run -n sam3 --no-capture-output python scripts/export_onnx.py
conda run -n sam3 --no-capture-output python scripts/validate_onnx.py
conda run -n sam3 --no-capture-output python scripts/build_engines.py
conda run -n sam3 --no-capture-output python scripts/run_trt_inference.py
conda run -n sam3 --no-capture-output python scripts/compare_backends.py
conda run -n sam3 --no-capture-output python scripts/benchmark_stability.py
conda run -n sam3 --no-capture-output python -m pytest -q tests
conda run -n sam3 --no-capture-output python scripts/package_sdk.py
```

# Conversion notes

- Source weights: `checkpoints_5.pt`, key `model`, loaded strictly into the official model (zero missing and unexpected keys).
- Opset: 20. All three models pass `onnx.checker` and execute with ONNX Runtime CUDA.
- `_addmm_activation` was decomposed locally during export because ONNX has no exporter for that private PyTorch operator. Official source was not modified.
- TensorRT builds are FP32. Initial FP16 tests were rejected: vision FPN mean absolute error reached 2.545 and decoder mask-logit maximum absolute error reached 42.69, producing empty or greatly expanded masks.
- TensorRT vs ONNX final Mask IoU is 0.948861.

## Complex RoPE limitation

ONNX/TensorRT do not support the official `view_as_complex` vision RoPE path. The export uses Meta's provided `apply_rotary_enc_real`, whose formula is mathematically equivalent and is ONNX-compatible. On this thin-wire fine-tune, tiny kernel-level numerical differences are amplified at one-pixel boundaries. Direct official-model A/B testing produced 0.699826 IoU between complex and real RoPE masks. Four real multiplication orderings produced the same result, so arithmetic reordering did not resolve it.

Consequently, ONNX matches its exact export-compatible PyTorch graph at 0.986848 IoU, while the default complex-RoPE BF16 PyTorch mask vs ONNX is 0.732414 and vs TensorRT is 0.760351. These values are reported rather than hidden.

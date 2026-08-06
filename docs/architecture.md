# Architecture

The fine-tuned checkpoint uses Meta's official SAM3 image model. The reference TensorRT repository targets a Hugging Face model with incompatible parameter names and split Q/K/V projections, so its weights are not remapped.

The implemented graph is:

```text
OpenCV BGR image -> official torchvision preprocessing
  -> official vision backbone -> vision-encoder.onnx -> vision-encoder.engine
Prompt -> packaged exact CLIP BPE tokenizer
  -> official language backbone -> text-encoder.onnx -> text-encoder.engine
Vision FPN + text features -> official geometry/encoder/decoder/segmentation heads
  -> decoder.onnx -> decoder.engine
Raw boxes/logits/masks -> NumPy/OpenCV postprocessing -> PredictionResult
```

All graph shapes are static. TensorRT contexts and shape-keyed device buffers are created once by `SAM3()`. Text features are cached by prompt. Engine outputs stay on CUDA between stages; only final decoder tensors return to the host.

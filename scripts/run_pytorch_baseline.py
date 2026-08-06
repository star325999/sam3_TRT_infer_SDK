from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_WEIGHT = ROOT / "sam3.pt"
FINETUNED_CHECKPOINT = ROOT / "checkpoints_5.pt"
IMAGE_DIR = ROOT / "test_imgs"
OUTPUT_DIR = ROOT / "outputs" / "pytorch"
PROMPT = "gold wire"
CONFIDENCE_THRESHOLD = 0.5


def load_model():
    started = time.perf_counter()
    model = build_sam3_image_model(
        checkpoint_path=str(OFFICIAL_WEIGHT), load_from_HF=False, device="cpu", eval_mode=True
    )
    checkpoint = torch.load(FINETUNED_CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Fine-tuned checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    del checkpoint
    model = model.cuda().eval()
    return model, time.perf_counter() - started


def infer(processor: Sam3Processor, image: Image.Image):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = processor.set_text_prompt(PROMPT, state)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    return output, {"image_encoder_seconds": t1 - t0, "text_and_decoder_seconds": t2 - t1, "total_seconds": t2 - t0}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the acceptance baseline")
    images = sorted(p for p in IMAGE_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    if not images:
        raise FileNotFoundError(f"No test image in {IMAGE_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    model, init_seconds = load_model()
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)

    # Warm up with one full request, then measure the same request formally.
    pil = Image.open(images[0]).convert("RGB")
    infer(processor, pil)
    output, timing = infer(processor, pil)
    masks = output["masks"].detach().cpu().numpy()[:, 0].astype(bool)
    scores = output["scores"].detach().float().cpu().numpy()
    boxes = output["boxes"].detach().float().cpu().numpy()
    h, w = np.asarray(pil).shape[:2]
    union = (masks.any(axis=0).astype(np.uint8) * 255) if len(masks) else np.zeros((h, w), np.uint8)
    instance_map = np.zeros((h, w), np.uint16)
    for index, mask in enumerate(masks, start=1):
        instance_map[mask] = index
    rgb = np.asarray(pil)
    overlay = rgb.copy()
    overlay[union > 0] = (0.35 * overlay[union > 0] + 0.65 * np.array([255, 40, 40])).astype(np.uint8)
    cv2.imwrite(str(OUTPUT_DIR / "mask.png"), union)
    cv2.imwrite(str(OUTPUT_DIR / "instance_map.png"), instance_map)
    cv2.imwrite(str(OUTPUT_DIR / "overlay.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    np.savez_compressed(OUTPUT_DIR / "raw_outputs.npz", masks=masks, scores=scores, boxes=boxes, instance_map=instance_map, union_mask=union)
    metrics = {
        "image": str(images[0]), "prompt": PROMPT, "confidence_threshold": CONFIDENCE_THRESHOLD,
        "model_initialization_seconds": init_seconds, **timing, "instance_count": int(len(masks)),
        "scores": scores.tolist(), "boxes_xyxy": boxes.tolist(), "foreground_pixels": int((union > 0).sum()),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()), "output_shape": list(union.shape), "output_dtype": str(union.dtype),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

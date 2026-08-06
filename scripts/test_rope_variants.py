"""Search ONNX-exportable real arithmetic orderings closest to PyTorch complex RoPE."""
import json
import numpy as np
import torch
from PIL import Image

import sam3.model.vitdet as vitdet
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.sam.rope import reshape_for_broadcast


def real_rope(mode):
    def apply(q, k, freqs_cis_real, freqs_cis_imag, repeat_freqs_k=False):
        qr, qi = q.float().reshape(*q.shape[:-1], -1, 2).unbind(-1)
        kr, ki = k.float().reshape(*k.shape[:-1], -1, 2).unbind(-1)
        fr = reshape_for_broadcast(freqs_cis_real, qr)
        fi = reshape_for_broadcast(freqs_cis_imag, qi)
        if repeat_freqs_k:
            count = kr.shape[-2] // qr.shape[-2]
            fr = fr.repeat(*([1] * (fr.ndim - 2)), count, 1)
            fi = fi.repeat(*([1] * (fi.ndim - 2)), count, 1)
        def multiply(a, b):
            if mode == "plain":
                return torch.stack((a * fr - b * fi, a * fi + b * fr), -1)
            if mode == "addcmul_left":
                return torch.stack((torch.addcmul(a * fr, b, fi, value=-1),
                                    torch.addcmul(a * fi, b, fr)), -1)
            if mode == "addcmul_right":
                return torch.stack((torch.addcmul(-b * fi, a, fr),
                                    torch.addcmul(b * fr, a, fi)), -1)
            return torch.stack((torch.sub(a * fr, b * fi), torch.add(a * fi, b * fr)), -1)
        return multiply(qr, qi).flatten(3).type_as(q), multiply(kr, ki).flatten(3).type_as(k)
    return apply


m = build_sam3_image_model(checkpoint_path="sam3.pt", load_from_HF=False, device="cpu")
state = torch.load("checkpoints_5.pt", map_location="cpu", weights_only=True, mmap=True)
m.load_state_dict(state["model"], strict=True)
m = m.cuda().eval()
processor = Sam3Processor(m, confidence_threshold=0.5)
image = Image.open("test_imgs/1_2d.jpg").convert("RGB")

def run():
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = processor.set_text_prompt("gold wire", processor.set_image(image))
    return output["masks"].cpu().numpy().any(0)[0]

baseline = run()
results = {}
for block in m.backbone.vision_backbone.trunk.blocks:
    attention = block.attn
    if attention.use_rope and not attention.use_ve_rope:
        attention.use_rope_real = True
        if not hasattr(attention, "freqs_cis_real"):
            attention.register_buffer("freqs_cis_real", attention.freqs_cis.real)
            attention.register_buffer("freqs_cis_imag", attention.freqs_cis.imag)
for mode in ("plain", "addcmul_left", "addcmul_right", "explicit"):
    vitdet.apply_rotary_enc_real = real_rope(mode)
    candidate = run()
    intersection = np.logical_and(baseline, candidate).sum()
    union = np.logical_or(baseline, candidate).sum()
    results[mode] = {"pixels": int(candidate.sum()), "iou": float(intersection / union)}
print(json.dumps({"baseline_pixels": int(baseline.sum()), "variants": results}, indent=2))

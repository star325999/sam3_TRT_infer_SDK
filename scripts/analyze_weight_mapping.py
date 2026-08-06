import torch
from collections import Counter
from transformers import Sam3Config, Sam3Model

checkpoint = torch.load("checkpoints_5.pt", map_location="cpu", weights_only=True, mmap=True)["model"]
with torch.device("meta"):
    model = Sam3Model(Sam3Config())
hf = model.state_dict()
co = Counter(tuple(v.shape) for v in checkpoint.values())
ch = Counter(tuple(v.shape) for v in hf.values())
print("official", len(checkpoint), sum(v.numel() for v in checkpoint.values()))
print("hf", len(hf), sum(v.numel() for v in hf.values()))
print("official samples", [(k, tuple(v.shape)) for k, v in list(checkpoint.items())[:25]])
print("hf samples", [(k, tuple(v.shape)) for k, v in list(hf.items())[:25]])
print("unique shape pairs", sum(ch[s] == 1 and co[s] == 1 for s in ch), "of", len(hf))
print("shape multiset hf-only", sum((ch - co).values()), "official-only", sum((co - ch).values()))

from dataclasses import dataclass


@dataclass(frozen=True)
class SAM3Config:
    image_size: int = 1008
    context_length: int = 32
    score_threshold: float = 0.5
    mask_threshold: float = 0.5

"""Precision and execution settings for the distilled SeedVR2 7B upscaler."""
from dataclasses import dataclass
import math
from pathlib import Path

import torch


@dataclass(frozen=True)
class SeedVR2Config:
    quant_mode: str = "int8_convrot"
    compute_dtype: torch.dtype = torch.bfloat16
    attention_backend: str = "auto"
    compile_mode: str = "none"
    keep_bf16_patterns: tuple[str, ...] = ("blocks.35",)
    group_size: int = 256
    lora_path: str | Path | None = None
    lora_scale: float = 1.0
    vae_dtype: torch.dtype = torch.float16
    vae_fp32_fallback: bool = True

    def __post_init__(self):
        if self.quant_mode not in ("none", "int8_convrot", "fp8_e4m3"):
            raise ValueError(f"Unknown quant_mode {self.quant_mode!r}")
        if self.attention_backend not in ("auto", "sageattention", "sdpa"):
            raise ValueError(f"Unknown attention_backend {self.attention_backend!r}")
        if self.compile_mode not in ("none", "regional", "full"):
            raise ValueError(f"Unknown compile_mode {self.compile_mode!r}")
        size = self.group_size
        if type(size) is not int or size < 4 or size & (size - 1) or (size.bit_length() - 1) % 2:
            raise ValueError("ConvRot group_size must be a power of four >= 4")
        if not math.isfinite(self.lora_scale):
            raise ValueError("Expected finite lora_scale")
        for dtype in (self.compute_dtype, self.vae_dtype):
            if dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError(f"Unsupported compute precision {dtype}")

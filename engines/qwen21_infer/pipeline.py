"""Eight-step Qwen-Image-2.1-Turbo generation and multi-image RGBA editing."""

import gc
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from shared_ops import load_lora

from .config import QwenImage21TurboScheduleConfig, QwenImage21VAEConfig
from .models.dit import QwenImage21KVCache
from .models.vae import QwenImage21VAE
from .runtime.compile import compile_dit
from .runtime.loader import checkpoint_path as _checkpoint
from .runtime.loader import load_dit, load_safetensors
from .runtime.scheduler import QwenImage21TurboScheduler


def calculate_dimensions(target_area, ratio):
    """Return (width, height) on the 32-pixel image grid."""
    if target_area <= 0 or ratio <= 0:
        raise ValueError("Image area and aspect ratio must be positive")
    width = math.sqrt(target_area * ratio)
    return max(32, round(width / 32) * 32), max(32, round(width / ratio / 32) * 32)


@dataclass(frozen=True)
class InferenceStats:
    prefill_ms: float
    step_ms: tuple[float, ...]
    peak_vram_bytes: int | None


class QwenImage21TurboPipeline:
    """Generate from precomputed VLM embeddings or an optional local Qwen3-VL encoder."""

    def __init__(self, dit, vae, scheduler=None, *, device=None, staged_vram=False, text_encoder=None):
        self.device = torch.device(device or next(dit.parameters()).device)
        self.staged_vram = staged_vram
        placement = "cpu" if staged_vram else self.device
        self.dit = dit.eval().to(placement)
        self.vae = vae.eval().to(placement)
        self.scheduler = scheduler or QwenImage21TurboScheduler()
        self.text_encoder = text_encoder

    @classmethod
    def from_pretrained(cls, model_dir, *, device="cuda", dtype=torch.bfloat16, vae_dtype=None,
                        attention_backend="auto", use_flex_attention=False, compile_mode="none",
                        staged_vram=False, load_text_encoder=False, quantization: str = "none",
                        dit_checkpoint: str | Path | None = None, lora_path: str | Path | None = None,
                        lora_scale: float = 1.0):
        """Load a local release, validating all checkpoint keys and shapes before assignment."""
        if quantization not in ("none", "int8", "int8_convrot"):
            raise ValueError("quantization must be none, int8, or int8_convrot")
        root = Path(model_dir)
        vae_dir = root / "vae"
        placement = "cpu" if staged_vram else device
        dit = load_dit(root, device=placement, dtype=dtype, attention_backend=attention_backend,
                       use_flex_attention=use_flex_attention, quantization=quantization, dit_checkpoint=dit_checkpoint)
        if lora_path is not None:
            load_lora(dit, lora_path, scale=lora_scale, merge=(quantization == "none" and dit_checkpoint is None))
        with torch.device("meta"):
            vae = QwenImage21VAE(QwenImage21VAEConfig.from_json(vae_dir / "config.json"))
        load_safetensors(vae, _checkpoint(vae_dir), device=placement, dtype_override=vae_dtype or dtype)
        scheduler = QwenImage21TurboScheduler(QwenImage21TurboScheduleConfig.from_model_index(root / "model_index.json"))
        encoder = None
        if load_text_encoder:
            from .runtime.text_encoder import Qwen3VLPromptEncoder

            encoder = Qwen3VLPromptEncoder(root, device=placement, dtype=dtype)
        return cls(compile_dit(dit, compile_mode), vae, scheduler, device=device,
                   staged_vram=staged_vram, text_encoder=encoder)

    @contextmanager
    def _resident(self, module):
        if self.staged_vram:
            module.to(self.device)
        try:
            yield
        finally:
            if self.staged_vram:
                module.to("cpu")

    def _encode_images(self, images, batch, dtype):
        latents, shapes = [], []
        with self._resident(self.vae):
            for image in images:
                rgba = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None, :, None]
                rgba = (rgba.float() / 127.5 - 1).to(self.device, self.vae.quant_conv.weight.dtype)
                z = self.vae.normalize_latents(self.vae.encode_mode(rgba))
                shapes.append(tuple(z.shape[-3:]))
                packed = z.flatten(2).transpose(1, 2).to(dtype)
                latents.append(packed.expand(batch, -1, -1))
        return torch.cat(latents, dim=1), shapes

    def _decode(self, latents, h, w, output_type):
        batch, _, channels = latents.shape
        with self._resident(self.vae):
            z = latents.transpose(1, 2).reshape(batch, channels, 1, h, w).to(self.vae.post_quant_conv.weight.dtype)
            rgba = self.vae.decode(self.vae.denormalize_latents(z))[:, :, 0]
        pixels = (rgba.float() * 0.5 + 0.5).clamp(0, 1).cpu()
        if output_type == "pt":
            return pixels
        array = pixels.permute(0, 2, 3, 1).contiguous().numpy()
        if output_type == "np":
            return array
        images = [Image.fromarray((sample * 255).round().astype(np.uint8)) for sample in array]
        return images[0] if len(images) == 1 else images

    @torch.inference_mode()
    def __call__(self, *, prompt=None, prompt_embeds=None, prompt_embeds_mask=None, image_pad_mask=None,
                 condition_images=None, height=None, width=None, output_resolution=1024, sigmas=None,
                 seed=None, latents=None, use_kv_cache=True, output_type="pil", return_stats=False,
                 step_callback=None):
        """Return PIL RGBA, float BCHW (pt), float BHWC (np), or packed normalized latents.

        PIL batches return a list. With return_stats, step_ms includes the prefill at index zero.
        step_callback receives (zero-based index, updated latents, predicted velocity).
        """
        if output_type not in ("pil", "pt", "np", "latent"):
            raise ValueError(f"Unknown output_type {output_type!r}")
        if (prompt is None) == (prompt_embeds is None):
            raise ValueError("Supply exactly one of prompt and prompt_embeds")
        track_cuda = return_stats and self.device.type == "cuda"
        if track_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        images = []
        conditions = [condition_images] if isinstance(condition_images, Image.Image) else condition_images
        for image in conditions or ():
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            size = calculate_dimensions(output_resolution**2, image.width / image.height)
            images.append(image.convert("RGBA").resize(size, Image.Resampling.LANCZOS))
        default_w, default_h = images[-1].size if images else (output_resolution, output_resolution)
        scale = self.vae.config.scale_factor_spatial
        h = 2 * ((default_h if height is None else height) // (2 * scale))
        w = 2 * ((default_w if width is None else width) // (2 * scale))
        if min(h, w) < 2:
            raise ValueError("Output dimensions must cover at least two latent cells on each axis")
        if prompt_embeds is None:
            if self.text_encoder is None:
                raise ValueError("Raw prompts require load_text_encoder=True")
            with self._resident(self.text_encoder.text_encoder):
                prompt_embeds, prompt_embeds_mask, image_pad_mask = self.text_encoder(prompt, images)
        batch, text_len, _ = prompt_embeds.shape
        dtype = self.dit.img_in.weight.dtype
        prompt_embeds = prompt_embeds.to(self.device, dtype)
        if prompt_embeds_mask is not None:
            prompt_embeds_mask = prompt_embeds_mask.to(self.device, torch.bool)
            if prompt_embeds_mask.all():
                prompt_embeds_mask = None
        if image_pad_mask is None:
            if images:
                raise ValueError("Editing from prompt_embeds requires an image_pad_mask")
            image_pad_mask = torch.zeros(batch, text_len, dtype=torch.bool, device=self.device)
        image_pad_mask = image_pad_mask.to(self.device, torch.bool)
        if image_pad_mask.shape != (batch, text_len):
            raise ValueError("image_pad_mask must match the prompt's batch and sequence dimensions")

        condition, shapes = self._encode_images(images, batch, dtype) if images else (None, [])
        image_pad_mask = torch.cat([image_pad_mask, image_pad_mask.new_ones(batch, h * w // 4)], dim=1)
        img_shapes = [shapes + [(1, h, w)]] * batch
        channels = self.vae.config.z_dim
        if latents is None:
            generator = None if seed is None else torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(batch, channels, h, w, dtype=dtype, device="cpu", generator=generator)
            latents = noise.flatten(2).transpose(1, 2)
        if latents.shape != (batch, h * w, channels):
            raise ValueError(f"Expected packed latents with shape {(batch, h * w, channels)}")
        latents = latents.to(self.device, dtype)
        scheduler = self.scheduler if sigmas is None else QwenImage21TurboScheduler(
            replace(self.scheduler.config, sample_sigmas=tuple(sigmas))
        )
        cache = None
        if use_kv_cache and self.dit.config.causal_condition:
            cache = QwenImage21KVCache(len(self.dit.transformer_blocks))
        timings = []
        with self._resident(self.dit):
            for i, train_timestep in enumerate(scheduler.timesteps):
                if track_cuda:
                    torch.cuda.synchronize(self.device)
                if return_stats:
                    start = perf_counter()
                mode = None if cache is None else ("extract" if i == 0 else "cached")
                model_input = latents if condition is None else torch.cat((condition, latents), dim=1)
                timestep = train_timestep.to(self.device, dtype).expand(batch) / scheduler.config.num_train_timesteps
                pred = self.dit(model_input, prompt_embeds, timestep, img_shapes, image_pad_mask,
                                encoder_hidden_states_mask=prompt_embeds_mask, kv_cache=cache, kv_cache_mode=mode)
                velocity = pred[:, -h * w:]
                latents = scheduler.step(velocity, i, latents)
                if return_stats:
                    if track_cuda:
                        torch.cuda.synchronize(self.device)
                    timings.append((perf_counter() - start) * 1000)
                if step_callback is not None:
                    step_callback(i, latents, velocity)
        del cache
        result = latents if output_type == "latent" else self._decode(latents, h, w, output_type)
        if return_stats:
            peak = torch.cuda.max_memory_allocated(self.device) if track_cuda else None
            return result, InferenceStats(timings[0], tuple(timings), peak)
        return result

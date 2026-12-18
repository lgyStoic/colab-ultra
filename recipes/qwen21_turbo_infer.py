#!/usr/bin/env python3
"""Benchmark Qwen-Image-2.1-Turbo on a Colab L4.

Run `colab-ultra sync-remote` and pre-stage the bf16 variant with its manifest
in the shared Drive model library. Then run:
    colab-ultra exec -s l4 -f recipes/qwen21_turbo_infer.py

Use --dry-run or CU_DRY_RUN=1 to preview the run locally with stdlib Python.
"""

import gc
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean
from time import perf_counter


DRIVE_ROOT = Path("/content/drive/MyDrive/ColabUltra")
MODEL = "qwen-image-2.1-turbo"
VARIANT = "bf16"
MODEL_DIR = Path("/content/models") / MODEL / VARIANT
SEED = 42
EDIT_INPUT_SIZE = 512
PROMPTS = {
    "neon": 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night, reflections on wet pavement, photorealistic',
    "capybara": "A cute capybara wearing a wizard hat, reading a glowing spellbook by candlelight, oil painting, transparent background",
    "edit": "Turn this into a glossy 3D glass sculpture floating in a sunny studio",
}
# Output stem, prompt, square output size, and KV-cache setting.
CASES = (
    ("t2i_1024_neon", "neon", 1024, True),
    ("t2i_1024_neon_nocache", "neon", 1024, False),
    ("t2i_1024_capybara_rgba", "capybara", 1024, True),
    ("t2i_2048_neon", "neon", 2048, True),
    ("edit_1024_result", "edit", 1024, True),
)


def ensure_transformers():
    # Probe in a fresh interpreter so an outdated import cannot survive the upgrade.
    probe = [sys.executable, "-c", "from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor"]
    if subprocess.run(probe, capture_output=True).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                        "transformers", "accelerate", "safetensors", "pillow"], check=True)
        subprocess.run(probe, check=True)


def ensure_sageattention(sm_major):
    if sm_major >= 8 and importlib.util.find_spec("sageattention") is None:
        result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sageattention==1.0.6"])
        if result.returncode:
            print(f"[Dependencies] SageAttention install failed (exit {result.returncode})", flush=True)
        importlib.invalidate_caches()


def package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def stage_model(models):
    variant_dir = models.variant_dir(MODEL, VARIANT)
    entries = models.read_manifest(variant_dir)["files"]
    if not entries:
        raise FileNotFoundError(f"Pre-stage {MODEL}/{VARIANT} with a populated manifest at {variant_dir}")
    files = {name: entry.get("source") or f"hf://Qwen/Qwen-Image-2.1-Turbo/{name}"
             for name, entry in entries.items()}
    models.ensure(MODEL, VARIANT, files, to=MODEL_DIR)
    return MODEL_DIR


def encode_prompts(model_dir, edit_input_img, torch):
    from qwen21_infer.runtime.text_encoder import Qwen3VLPromptEncoder

    encoder = Qwen3VLPromptEncoder(model_dir, device="cuda", dtype=torch.bfloat16)
    embeddings = {}
    for key, prompt in PROMPTS.items():
        images = [edit_input_img] if key == "edit" else None
        embeddings[key] = tuple(tensor.cpu() for tensor in encoder(prompt, condition_images=images))
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 1] CUDA memory allocated after unload: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    return embeddings


def print_summary(summary):
    print(f"\n{summary['gpu']} | PyTorch {summary['pytorch']} | CUDA {summary['cuda']} | "
          f"SageAttention {summary['sageattention']} | Attention {summary['attention_backend']}")
    print(f"{'Case':<27} {'Prefill ms':>11} {'DiT s':>8} {'Total s':>8} {'Peak GB':>8}")
    for name, case in summary["cases"].items():
        print(f"{name:<27} {case['prefill_ms']:>11.1f} {case['dit_s']:>8.3f} "
              f"{case['total_s']:>8.3f} {case['peak_vram_gb']:>8.2f}")
    comparison = summary["kv_cache_comparison"]
    print(f"KV cache speedup: {comparison['dit_speedup']:.2f}x DiT, {comparison['total_speedup']:.2f}x total")
    print(f"RGBA pixel difference (0–255): max={comparison['max_pixel_diff']}, "
          f"mean={comparison['mean_pixel_diff']:.4f}")
    alpha = summary["cases"]["t2i_1024_capybara_rgba"]["alpha_stats"]
    print(f"Capybara alpha (0–255): min={alpha['min']}, max={alpha['max']}, mean={alpha['mean']:.2f}")


def run_benchmark(run_name, out_dir):
    scripts = str(DRIVE_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from cu_remote import models

    ensure_transformers()
    import torch

    sm_major, sm_minor = torch.cuda.get_device_capability()
    ensure_sageattention(sm_major)

    from PIL import Image, ImageChops, ImageDraw, ImageStat
    from qwen21_infer import QwenImage21TurboPipeline
    from qwen21_infer.ops.attention import _available

    model_dir = stage_model(models)
    out_dir.mkdir(parents=True, exist_ok=True)
    edit_input_img = Image.new("RGBA", (EDIT_INPUT_SIZE, EDIT_INPUT_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(edit_input_img)
    draw.rounded_rectangle((56, 56, 455, 455), radius=76, fill="#184878")
    draw.ellipse((106, 106, 405, 405), fill="#24ABC1")
    draw.polygon([(256, 126), (368, 339), (144, 339)], fill="#FFD166")
    edit_input_img.save(out_dir / "edit_input.png")

    print("[Stage 1] Encoding three prompts with Qwen3-VL", flush=True)
    embeddings = encode_prompts(model_dir, edit_input_img, torch)

    print("[Stage 2] Loading DiT and VAE", flush=True)
    pipe = QwenImage21TurboPipeline.from_pretrained(
        model_dir, device="cuda", dtype=torch.bfloat16, attention_backend="auto",
        staged_vram=False, load_text_encoder=False,
    )
    dense_backend = "sdpa"
    if sm_major >= 8 and pipe.dit.config.attention_head_dim in (64, 128):
        dense_backend = next((name for name in ("sageattention", "flash_attn") if _available(name)), "sdpa")
    summary = {
        "run_name": run_name,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": f"{sm_major}.{sm_minor}",
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "sageattention": package_version("sageattention"),
        "attention_backend": {"requested": "auto", "prefill": "sdpa", "dense_selected": dense_backend},
        "seed": SEED,
        "cases": {},
    }
    neon_images = {}
    for name, key, size, use_kv_cache in CASES:
        print(f"[Stage 2] {name} ({size}x{size}, KV cache={use_kv_cache})", flush=True)
        edit = key == "edit"
        if size == 2048:
            pipe.vae.enable_tiling(tile_sample_min_height=1152, tile_sample_min_width=1152,
                                   tile_sample_stride_height=1024, tile_sample_stride_width=1024)
        embed, mask, image_pad_mask = embeddings[key]
        start = perf_counter()
        try:
            pixels, stats = pipe(
                prompt_embeds=embed, prompt_embeds_mask=mask, image_pad_mask=image_pad_mask,
                condition_images=[edit_input_img] if edit else None,
                # Match the VAE's edit reference grid to the precomputed vision tokens.
                output_resolution=EDIT_INPUT_SIZE if edit else size, width=size, height=size,
                use_kv_cache=use_kv_cache, seed=SEED, return_stats=True, output_type="pt",
            )
            total_s = perf_counter() - start
        finally:
            if size == 2048:
                pipe.vae.use_tiling = False

        rgba = pixels[0].permute(1, 2, 0).mul(255).round().to(torch.uint8).contiguous().numpy()
        image = Image.fromarray(rgba).convert("RGBA")
        filename = f"{name}.png"
        image.save(out_dir / filename)
        case = {
            "file": filename,
            "width": size,
            "height": size,
            "use_kv_cache": use_kv_cache,
            "prefill_ms": stats.prefill_ms,
            "step_ms": stats.step_ms,
            "dit_s": sum(stats.step_ms) / 1000,
            "total_s": total_s,
            "peak_vram_gb": stats.peak_vram_bytes / 1e9,
        }
        summary["cases"][name] = case
        if key == "capybara":
            alpha = ImageStat.Stat(image.getchannel("A"))
            alpha_min, alpha_max = alpha.extrema[0]
            case["alpha_stats"] = {"min": alpha_min, "max": alpha_max, "mean": alpha.mean[0]}
        if key == "neon" and size == 1024:
            neon_images[use_kv_cache] = image

    cached = summary["cases"]["t2i_1024_neon"]
    uncached = summary["cases"]["t2i_1024_neon_nocache"]
    diff = ImageStat.Stat(ImageChops.difference(neon_images[True], neon_images[False]))
    summary["kv_cache_comparison"] = {
        "dit_speedup": uncached["dit_s"] / cached["dit_s"],
        "total_speedup": uncached["total_s"] / cached["total_s"],
        "max_pixel_diff": max(high for _, high in diff.extrema),
        "mean_pixel_diff": mean(diff.mean),
    }
    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_summary(summary)
    print(f"Saved benchmark to {summary_path}", flush=True)


def main():
    run_name = os.environ.get("QWEN21_RUN_NAME", "l4_smoke_v1")
    if run_name in ("", ".", "..") or any(char in run_name for char in ("/", "\\", "\x00")):
        raise SystemExit("QWEN21_RUN_NAME must be a single directory name")
    out_dir = DRIVE_ROOT / "qwen21_test" / "runs" / run_name
    if "--dry-run" in sys.argv[1:] or os.environ.get("CU_DRY_RUN") == "1":
        print(f"Dry run: {run_name}")
        print(f"Stage weights: {DRIVE_ROOT / 'models' / MODEL / VARIANT} -> {MODEL_DIR}")
        print(f"Output: {out_dir}")
        print(f"Stage 1: create {EDIT_INPUT_SIZE}x{EDIT_INPUT_SIZE} RGBA edit_input.png and encode three prompts")
        for name, prompt in PROMPTS.items():
            print(f"  {name}: {prompt}")
        print(f"Stage 2: run five cases (seed={SEED}) and write benchmark_summary.json")
        for name, _, size, use_kv_cache in CASES:
            cache = "on" if use_kv_cache else "off"
            print(f"  {size}x{size}  KV cache={cache:<3}  {name}.png")
        return
    run_benchmark(run_name, out_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Train Qwen-Image-2.1-Turbo LoRA adapters from cached PyTorch samples.

Each sample contains one clean normalized target `latent` and `prompt_embeds`,
with optional `prompt_embeds_mask` and `image_pad_mask` over the prompt. Edit
samples include ordered `condition_latents` and may supply `condition_shapes`
for the references or `img_shapes` for references followed by the target.
Give explicit shapes for packed latents when their spatial grid is ambiguous.
With no image mask, reference slots are appended to the prompt in cache order.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

DEFAULT_MODEL_DIR = Path("/content/models/qwen-image-2.1-turbo/bf16")
CONVROT_CHECKPOINT = Path("int8-convrot/qwen_image_2.1_turbo_int8_convrot.safetensors")


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dit-checkpoint", type=Path)
    parser.add_argument("--dit-quant", choices=("int8_convrot", "bf16"), default="int8_convrot")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=1000, help="Number of optimizer steps")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--timestep-sampling", choices=("turbo_grid", "logit_normal"), default="turbo_grid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-lora", type=Path, help="Initialize adapters from weights with a fresh optimizer")
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and show the training plan")
    args = parser.parse_args(argv)
    for key in ("rank", "steps", "grad_accum", "save_every"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not math.isfinite(args.alpha):
        parser.error("--alpha must be finite")
    if not 0 <= args.dropout <= 1:
        parser.error("--dropout must be between 0 and 1")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be between 0 and 2**64 - 1")
    if not args.cache_dir.is_dir():
        parser.error(f"Cache directory does not exist: {args.cache_dir}")
    samples = sorted(path for path in args.cache_dir.rglob("*.pt") if path.is_file())
    if not samples:
        parser.error(f"No cached .pt samples in {args.cache_dir}")
    output_parent = next(path for path in (args.output_dir, *args.output_dir.parents) if path.exists())
    if not output_parent.is_dir():
        parser.error(f"Output path contains a file: {output_parent}")
    if args.dit_checkpoint is not None and args.dit_quant != "int8_convrot":
        parser.error("--dit-checkpoint requires --dit-quant int8_convrot")
    if args.dit_quant == "int8_convrot" and args.dit_checkpoint is None:
        staged = args.model_dir.parent / CONVROT_CHECKPOINT
        if staged.is_file():
            args.dit_checkpoint = staged
    for path in (args.dit_checkpoint, args.resume_lora):
        if path is not None and not path.is_file():
            parser.error(f"Checkpoint does not exist: {path}")
    transformer = args.model_dir / "transformer"
    if not (transformer / "config.json").is_file():
        parser.error(f"DiT config does not exist in {transformer}")
    weights = transformer / "diffusion_pytorch_model.safetensors"
    if args.dit_checkpoint is None and not (weights.is_file() or weights.with_suffix(".safetensors.index.json").is_file()):
        parser.error(f"DiT weights or shard index do not exist in {transformer}")
    return args, samples


def _image_shapes(value):
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], int):
        value = [value]
    elif value and len(value) == 1 and len(value[0]) and isinstance(value[0][0], (tuple, list)):
        value = value[0]
    shapes = []
    for shape in value:
        shape = tuple(shape)
        if len(shape) == 2:
            shape = (1, *shape)
        if len(shape) != 3 or shape[0] != 1 or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError("Image shapes must be positive (1, height, width) grids")
        shapes.append(shape)
    return shapes


def _pack_latent(latent, shape):
    if latent.ndim == 5 and latent.shape[2] == 1:
        grid = (1, *latent.shape[-2:])
        if shape is not None and shape != grid:
            raise ValueError(f"Image shape {shape} does not match latent grid {grid}")
        shape = grid
        latent = latent.flatten(2).transpose(1, 2)
    elif latent.ndim == 2:
        latent = latent.unsqueeze(0)
    if latent.ndim != 3 or latent.shape[0] != 1 or not latent.is_floating_point():
        raise ValueError("Expected one floating-point latent in [1, C, 1, H, W], [1, H*W, C], or [H*W, C] format")
    tokens = latent.shape[1]
    if not tokens or tokens % 4:
        raise ValueError("Each latent must fill whole four-token image slots")
    if shape is None:
        # Infer the closest even-sided grid when a packed sample has no spatial metadata.
        slots = tokens // 4
        height = next(side for side in range(math.isqrt(slots), 0, -1) if slots % side == 0)
        shape = (1, 2 * height, 2 * (slots // height))
    if math.prod(shape) != tokens:
        raise ValueError(f"Image shape {shape} does not match its {tokens} latent tokens")
    return latent, shape


def _prepare_sample(sample, device, dtype):
    import torch
    from torch.nn.functional import pad

    conditions = sample.get("condition_latents")
    if conditions is None:
        conditions = ()
    if not isinstance(conditions, (list, tuple)):
        raise ValueError("condition_latents must be a list of reference latents")
    shapes = _image_shapes(sample.get("img_shapes", ()))
    if shapes and len(shapes) not in (len(conditions), len(conditions) + 1):
        raise ValueError("img_shapes must describe the references and optionally the target")
    target_shape = shapes[-1] if len(shapes) == len(conditions) + 1 else None
    target, target_shape = _pack_latent(sample["latent"], target_shape)
    condition_shapes = _image_shapes(sample.get("condition_shapes", shapes[:len(conditions)]))
    if condition_shapes and len(condition_shapes) != len(conditions):
        raise ValueError("condition_shapes must match condition_latents")
    packed = [_pack_latent(latent, condition_shapes[i] if condition_shapes else None)
              for i, latent in enumerate(conditions)]
    if any(latent.shape[-1] != target.shape[-1] for latent, _ in packed):
        raise ValueError("Reference and target latents must have the same channel count")
    reference_slots = [latent.shape[1] // 4 for latent, _ in packed]

    prompt = sample["prompt_embeds"]
    if prompt.ndim == 2:
        prompt = prompt.unsqueeze(0)
    if prompt.ndim != 3 or prompt.shape[0] != 1:
        raise ValueError("prompt_embeds must describe one prompt")
    prompt_len = prompt.shape[1]
    valid = sample.get("prompt_embeds_mask")
    if valid is not None:
        if valid.shape not in ((prompt_len,), (1, prompt_len)):
            raise ValueError("prompt_embeds_mask must match prompt_embeds")
        valid = valid.reshape(1, prompt_len).to(device, torch.bool)
    slots = sample.get("image_pad_mask")
    nref = sum(reference_slots)
    ntarget = target.shape[1] // 4
    if slots is None:
        if nref:
            prompt = pad(prompt, (0, 0, 0, nref))
            if valid is not None:
                valid = pad(valid, (0, nref), value=True)
        slots = torch.zeros((1, prompt_len + nref), dtype=torch.bool)
        slots[:, prompt_len:] = True
    else:
        if slots.shape in ((prompt_len + ntarget,), (1, prompt_len + ntarget)):
            slots = slots.reshape(1, -1)
            if not slots[:, -ntarget:].all():
                raise ValueError("Target image slots must form the image_pad_mask suffix")
            slots = slots[:, :prompt_len]
        elif slots.shape not in ((prompt_len,), (1, prompt_len)):
            raise ValueError("image_pad_mask must match the prompt and may include target slots")
        slots = slots.reshape(1, prompt_len).bool()
        positions = slots[0].nonzero(as_tuple=True)[0].tolist()
        if len(positions) != nref:
            raise ValueError("image_pad_mask must contain one reference slot per four reference tokens")
        start = 0
        for count in reference_slots:
            if positions[start + count - 1] - positions[start] != count - 1:
                raise ValueError("Slots for each reference image must be contiguous")
            start += count

    refs = torch.cat([latent for latent, _ in packed], dim=1).to(device, dtype) if packed else None
    return (target.to(device, torch.float32), refs, prompt.to(device, dtype), pad(slots, (0, ntarget), value=True).to(device),
            valid, [[shape for _, shape in packed] + [target_shape]])


def _flow_matching_loss(dit, sample, timestep, device, dtype):
    import torch
    from torch.nn import functional as F

    x0, refs, prompt, slots, valid, shapes = _prepare_sample(sample, device, dtype)
    x1 = torch.randn_like(x0)
    x_t = ((1 - timestep) * x0 + timestep * x1).to(dtype)
    model_input = x_t if refs is None else torch.cat((refs, x_t), dim=1)
    pred = dit(model_input, prompt, timestep, shapes, slots, encoder_hidden_states_mask=valid, kv_cache=None)
    return F.mse_loss(pred[:, -x0.shape[1]:].float(), (x1 - x0).float())


def _train(args, samples):
    import torch

    engines = Path(__file__).resolve().parents[1] / "engines"
    if engines.is_dir():
        sys.path.insert(0, str(engines))
    from qwen21_infer.config import QwenImage21TurboScheduleConfig
    from qwen21_infer.runtime.loader import load_dit
    from qwen21_infer.runtime.scheduler import QwenImage21TurboScheduler
    from shared_ops import inject_lora, load_lora, lora_parameters, save_lora

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    if args.dit_quant == "int8_convrot" and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        dtype = torch.float16
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quantization = "none" if args.dit_quant == "bf16" else args.dit_quant
    # Materialize dense weights on CPU when quantizing a local BF16 release.
    placement = "cpu" if quantization == "int8_convrot" and args.dit_checkpoint is None else device
    dit = load_dit(args.model_dir, device=placement, dtype=dtype, attention_backend="sdpa",
                   quantization=quantization, dit_checkpoint=args.dit_checkpoint).to(device)
    dit.train()
    dit.enable_gradient_checkpointing()
    targets = inject_lora(dit, rank=args.rank, alpha=args.alpha, dropout=args.dropout)
    if not targets:
        raise ValueError("No LoRA projections found in the DiT")
    if args.resume_lora is not None:
        load_lora(dit, args.resume_lora)
    params = lora_parameters(dit)
    optimizer_class = torch.optim.AdamW
    if device.type == "cuda":
        try:
            from bitsandbytes.optim import AdamW8bit
        except (ImportError, OSError):
            pass
        else:
            optimizer_class = AdamW8bit
    optimizer = optimizer_class(params, lr=args.lr)
    warmup = min(100, max(1, args.steps // 10))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    grid = None
    if args.timestep_sampling == "turbo_grid":
        index = args.model_dir / "model_index.json"
        config = QwenImage21TurboScheduleConfig.from_model_index(index) if index.is_file() else None
        grid = QwenImage21TurboScheduler(config).sigmas[:-1].to(device)

    print(f"Training {len(targets)} LoRA projections on {device} ({dtype})", flush=True)
    with torch.enable_grad():
        for step in range(1, args.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            mean_loss = torch.zeros((), device=device)
            for _ in range(args.grad_accum):
                path = rng.choice(samples)
                sample = torch.load(path, map_location="cpu", weights_only=True)
                timestep = (grid[torch.randint(len(grid), (1,), device=device)] if grid is not None
                            else torch.randn(1, device=device).sigmoid())
                try:
                    loss = _flow_matching_loss(dit, sample, timestep, device, dtype) / args.grad_accum
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                loss.backward()
                mean_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            print(f"step {step}/{args.steps} loss={mean_loss.item():.6f}", flush=True)
            if step % args.save_every == 0 or step == args.steps:
                save_lora(dit, args.output_dir / f"lora-{step:06d}.safetensors", metadata={"step": str(step)})


def main(argv=None):
    args, samples = _parse_args(argv)
    if args.dry_run:
        plan = {key: value for key, value in vars(args).items() if key != "dry_run"}
        plan.update(samples=len(samples), tasks=["T2I", "I2I (single and multi-reference)"], attention_backend="sdpa",
                    gradient_checkpointing=True, kv_cache=None)
        print("Qwen-Image-2.1-Turbo LoRA training plan (dry run)")
        print(json.dumps(plan, indent=2, default=str))
        return 0
    import torch

    with torch.inference_mode(False):
        _train(args, samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

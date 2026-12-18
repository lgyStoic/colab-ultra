"""Validate safetensors headers before assigning one local shard at a time."""

import gc
import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def checkpoint_path(directory):
    weights = directory / "diffusion_pytorch_model.safetensors"
    index = weights.with_name(weights.name + ".index.json")
    return index if index.is_file() else weights


def load_dit(model_dir, *, device, dtype, attention_backend="auto", use_flex_attention=False,
             quantization="none", dit_checkpoint=None):
    """Materialize a DiT from a local release or a prequantized checkpoint."""
    from ..config import QwenImage21DiTConfig
    from ..models.dit import QwenImage21DiT
    from ..ops.quant import quantize_dit_int8

    dit_dir = Path(model_dir) / "transformer"
    quant_map = inspect_comfy_quant_map(dit_checkpoint) if dit_checkpoint is not None else None
    with torch.device("meta"):
        dit = QwenImage21DiT(QwenImage21DiTConfig.from_json(dit_dir / "config.json"),
                             attention_backend=attention_backend, use_flex_attention=use_flex_attention,
                             quant_map=quant_map)
    if dit_checkpoint is not None:
        load_safetensors(dit, dit_checkpoint, device=device, dtype_override=dtype,
                         ignore_suffixes=(".comfy_quant", ".comfy_attention.config"))
    else:
        load_safetensors(dit, checkpoint_path(dit_dir), device=device, dtype_override=dtype)
        if quantization in ("int8", "int8_convrot"):
            quantize_dit_int8(dit, convrot=(quantization == "int8_convrot"))
            if torch.device(device).type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
    return dit


def inspect_comfy_quant_map(path) -> dict[str, dict]:
    """Read the projection specs without materializing the checkpoint weights."""
    suffix = ".comfy_quant"
    quant_map = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not key.endswith(suffix):
                continue
            if handle.get_slice(key).get_dtype() != "U8":
                raise ValueError(f"{path}: {key} must be a uint8 JSON tensor")
            encoded = bytes(handle.get_tensor(key).flatten().tolist())
            try:
                spec = json.loads(encoded.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}: {key} must contain valid UTF-8 JSON") from exc
            if not isinstance(spec, dict):
                raise ValueError(f"{path}: {key} must contain a JSON object")
            quant_map[key.removesuffix(suffix)] = spec
    return quant_map


def _check_keys(expected, observed, path):
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing or unexpected:
        raise ValueError(f"{path}: missing_keys={missing}, unexpected_keys={unexpected}")


def load_safetensors(module, checkpoint, *, device=None, dtype_override=None, ignore_suffixes=()):
    """Strictly load a file or release index, materializing meta parameters on CPU by default."""
    path = Path(checkpoint)
    targets = module.state_dict()
    fixed_dtypes = {
        key: "F32" if key == "weight_scale" or key.endswith(".weight_scale") else "I8"
        for key, tensor in targets.items()
        if tensor.dtype == torch.int8 or key == "weight_scale" or key.endswith(".weight_scale")
    }
    targets = {key: (tensor.shape, tensor.device) for key, tensor in targets.items()}
    if path.name.endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        weight_map = {key: filename for key, filename in weight_map.items() if not key.endswith(ignore_suffixes)}
        _check_keys(targets.keys(), weight_map.keys(), path)
        shards = defaultdict(set)
        for key, filename in weight_map.items():
            shards[path.parent / filename].add(key)
    else:
        shards = {path: set(targets)}

    for shard, keys in shards.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            _check_keys(keys, {key for key in handle.keys() if not key.endswith(ignore_suffixes)}, shard)
            for key in keys:
                header = handle.get_slice(key)
                shape = tuple(header.get_shape())
                expected_shape, _ = targets[key]
                if shape != expected_shape:
                    raise ValueError(f"{shard}: {key} has shape {shape}, expected {tuple(expected_shape)}")
                expected_dtype = fixed_dtypes.get(key)
                if expected_dtype is not None and header.get_dtype() != expected_dtype:
                    raise ValueError(f"{shard}: {key} has dtype {header.get_dtype()}, expected {expected_dtype}")

    for shard, keys in shards.items():
        with safe_open(shard, framework="pt", device="cpu") as handle:
            tensors = {}
            for key in keys:
                _, target_device = targets[key]
                placement = device or ("cpu" if target_device.type == "meta" else target_device)
                tensor = handle.get_tensor(key)
                dtype = dtype_override if tensor.is_floating_point() and key not in fixed_dtypes else None
                tensors[key] = tensor.to(device=placement, dtype=dtype)
            module.load_state_dict(tensors, strict=False, assign=True)
            del tensors
    return module

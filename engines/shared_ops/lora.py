"""Low-rank adapters for dense and INT8 ConvRot projections."""

import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from .convrot import Int8ConvRotLinear

_LINEAR_TYPES = (nn.Linear, Int8ConvRotLinear)
_LORA_KEYS = ("lora_A.weight", "lora_B.weight", "alpha")


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear | Int8ConvRotLinear, rank: int = 16, alpha: float = 16.0,
                 dropout: float = 0.0, scale: float = 1.0, dtype: torch.dtype = torch.float32):
        super().__init__()
        if type(rank) is not int or rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(scale)
        if not math.isfinite(self.alpha) or not math.isfinite(self.scale):
            raise ValueError("LoRA alpha and scale must be finite")
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.base_layer = base_layer.requires_grad_(False)
        options = dict(device=base_layer.weight.device, dtype=dtype, bias=False)
        self.lora_A = nn.Linear(base_layer.in_features, rank, **options)
        self.lora_B = nn.Linear(rank, base_layer.out_features, **options)
        # nn.Linear initializes A with Kaiming uniform.
        nn.init.zeros_(self.lora_B.weight)
        self.train(base_layer.training)

    def forward(self, x):
        base_out = self.base_layer(x)
        inp = self.dropout(x).to(self.lora_A.weight.dtype)
        delta = self.lora_B(self.lora_A(inp)) * (self.alpha / self.rank * self.scale)
        return base_out + delta.to(base_out.dtype)


def inject_lora(model, *, target_modules=("to_q", "to_k", "to_v", "to_out.0", "gate_up", "gate_layer", "proj", "out"),
                rank=16, alpha=16.0, dropout=0.0, scale=1.0, freeze_base=True,
                dtype=torch.float32) -> list[str]:
    target_modules = tuple(target_modules)
    modules = dict(model.named_modules())
    wrapped_prefixes = tuple(f"{name}." if name else "" for name, module in modules.items()
                             if isinstance(module, LoRALinear))
    targets = sorted(name for name, module in modules.items()
                     if name and isinstance(module, _LINEAR_TYPES) and not name.startswith(wrapped_prefixes)
                     and any(name == target or name.endswith(f".{target}") for target in target_modules))
    if freeze_base:
        adapter_params = set(lora_parameters(model))
        for param in model.parameters():
            if param not in adapter_params:
                param.requires_grad_(False)
    for name in targets:
        _replace_module(model, name, LoRALinear(modules[name], rank, alpha, dropout, scale, dtype))
    return targets


def _replace_module(model, name, layer):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, layer)


def lora_parameters(model) -> list[nn.Parameter]:
    return [param for module in model.modules() if isinstance(module, LoRALinear)
            for param in (module.lora_A.weight, module.lora_B.weight)]


def lora_state_dict(model, *, prefix="diffusion_model.") -> dict[str, torch.Tensor]:
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            key = f"{prefix}{name}." if name else prefix
            state[f"{key}lora_A.weight"] = module.lora_A.weight.detach().cpu().contiguous()
            state[f"{key}lora_B.weight"] = module.lora_B.weight.detach().cpu().contiguous()
            state[f"{key}alpha"] = torch.tensor(module.alpha, dtype=torch.float32, device="cpu")
    return state


def save_lora(model, path, *, prefix="diffusion_model.", metadata=None):
    """Write a LoRA checkpoint, replacing the destination once the write succeeds."""
    from safetensors.torch import save_file

    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        save_file(lora_state_dict(model, prefix=prefix), temp, metadata=metadata)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@torch.no_grad()
def load_lora(model, path, *, scale=1.0, strict=True, merge=False) -> list[str]:
    """Load adapter weights, optionally folding them into dense projections."""
    from safetensors.torch import load_file

    scale = float(scale)
    if not math.isfinite(scale):
        raise ValueError("LoRA scale must be finite")
    groups = {}
    errors = []
    for key, tensor in load_file(path, device="cpu").items():
        name = key
        for prefix in ("diffusion_model.", "transformer."):
            if name.startswith(prefix):
                name = name.removeprefix(prefix)
                break
        for suffix in _LORA_KEYS:
            if name == suffix or name.endswith(f".{suffix}"):
                module_name = name.removesuffix(suffix).removesuffix(".")
                group = groups.setdefault(module_name, {})
                if suffix in group:
                    errors.append(f"Duplicate LoRA key {key!r}")
                group[suffix] = tensor
                break
        else:
            errors.append(f"Unexpected LoRA key {key!r}")

    updates = {}
    for name, tensors in sorted(groups.items()):
        try:
            layer = model.get_submodule(name)
        except AttributeError:
            errors.append(f"Unknown LoRA target {name!r}")
            continue
        base = layer.base_layer if isinstance(layer, LoRALinear) else layer
        if not isinstance(base, _LINEAR_TYPES):
            errors.append(f"Unsupported LoRA target {name!r}")
            continue
        a, b, alpha = (tensors.get(key) for key in _LORA_KEYS)
        if (a is None or b is None or a.ndim != 2 or b.ndim != 2 or not a.shape[0]
                or not a.is_floating_point() or not b.is_floating_point()
                or a.shape[1] != base.in_features or b.shape != (base.out_features, a.shape[0])):
            errors.append(f"Missing or incompatible LoRA weights for {name!r}")
            continue
        rank = a.shape[0]
        if alpha is not None and (alpha.numel() != 1 or alpha.is_complex() or not math.isfinite(alpha.item())):
            errors.append(f"Invalid LoRA alpha for {name!r}")
            continue
        if isinstance(layer, LoRALinear) and layer.rank != rank:
            errors.append(f"LoRA rank for {name!r} is {rank}, expected {layer.rank}")
            continue
        if not name and not (isinstance(layer, LoRALinear) or (merge and isinstance(layer, nn.Linear))):
            errors.append("Wrapping a LoRA target requires a named submodule")
            continue
        updates[name] = layer, a, b, float(rank if alpha is None else alpha.item())

    if strict and (errors or not updates):
        raise ValueError("\n".join(errors) if errors else f"No LoRA weights in {path}")
    for name, (layer, a, b, alpha) in updates.items():
        rank = a.shape[0]
        if merge and isinstance(layer, nn.Linear):
            device = layer.weight.device
            delta = b.to(device, torch.float32) @ a.to(device, torch.float32)
            layer.weight.copy_(layer.weight.float() + delta * (alpha / rank * scale))
            continue
        if not isinstance(layer, LoRALinear):
            layer = LoRALinear(layer, rank, alpha, scale=scale).requires_grad_(False)
            _replace_module(model, name, layer)
        layer.alpha, layer.scale = alpha, scale
        layer.lora_A.weight.copy_(a)
        layer.lora_B.weight.copy_(b)
    return list(updates)

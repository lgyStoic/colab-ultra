"""Merge unscaled PEFT A/B pairs offline, then rotate and pack eligible linears."""
from fnmatch import fnmatchcase
from functools import cache
import re

import torch
from torch import nn
from torch.nn import functional as F
from shared_ops.convrot import Int8ConvRotLinear, quantize_int8_rowwise, rotate_weight


def _lora_pairs(state, model):
    pairs = {}
    for key, tensor in state.items():
        match = re.fullmatch(r"(?:.*\.)?(blocks\.\d+\..+)\.lora_([AB])(?:\.default)?(?:\.weight)?", key)
        if match is None:
            raise ValueError(f"Unrecognized LoRA tensor {key}")
        path, side = match.groups()
        pair = pairs.setdefault(path, {})
        if side in pair:
            raise ValueError(f"Duplicate LoRA tensor for {path}.{side}")
        pair[side] = tensor
    for path, pair in pairs.items():
        module = model.get_submodule(path)
        if not isinstance(module, nn.Linear) or set(pair) != {"A", "B"}:
            raise ValueError(f"Incomplete or invalid LoRA target {path}")
        a, b = pair["A"], pair["B"]
        if a.ndim != 2 or b.shape != (module.out_features, a.size(0)) or a.size(1) != module.in_features:
            raise ValueError(f"Incompatible LoRA dimensions for {path}")
    return pairs


def merge_lora_weight(weight, a, b, scale):
    """SeedVR2 adapters already supply the intended rank scaling."""
    base = weight.to(torch.bfloat16)
    return base + (b.to(base) @ a.to(base)) * scale


@cache
def _fp8_mm_mode(device, out_dtype):
    if (device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9)
            or not hasattr(torch, "_scaled_mm")):
        return None
    # Some cuBLASLt builds on Ada accept scalar scales only. Probe at load time,
    # with the same layouts and output precision that the compiled blocks use.
    w = torch.zeros((32, 32), device=device, dtype=torch.float8_e4m3fn)
    bias = torch.zeros(32, device=device, dtype=out_dtype) if out_dtype != torch.float32 else None
    for mode, shape in (("rowwise", (32, 1)), ("tensorwise", (1, 1))):
        scale = torch.ones(shape, device=device, dtype=torch.float32)
        try:
            torch._scaled_mm(w, w.t(), scale, scale.t(), bias=bias, out_dtype=out_dtype)
            return mode
        except torch.OutOfMemoryError:
            raise
        except (RuntimeError, NotImplementedError):
            continue
    return None


def _quantize_fp8(x, rowwise):
    values = x.float()
    peak = values.abs().amax(dim=1 if rowwise else (0, 1), keepdim=True)
    scale = peak.clamp_min(1e-12) / 448.0
    return (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous(), scale


class FP8Linear(nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.mm_mode = _fp8_mm_mode(weight.device, weight.dtype)
        packed, scale = _quantize_fp8(weight.detach(), self.mm_mode == "rowwise")
        self.register_buffer("weight", packed)
        self.register_buffer("weight_scale", scale)
        self.register_buffer("bias", bias.detach().to(weight) if bias is not None else None)

    def _scaled_forward(self, x, bias):
        rows = x.reshape(-1, self.in_features)
        padding = -rows.size(0) % 16
        if padding:
            rows = F.pad(rows, (0, 0, 0, padding))
        packed, scale = _quantize_fp8(rows, self.mm_mode == "rowwise")
        # cuBLASLt supports fused half/bfloat16 bias but not float32 bias.
        fused_bias = bias if x.dtype != torch.float32 else None
        out = torch._scaled_mm(packed, self.weight.t(), scale, self.weight_scale.t(),
                               bias=fused_bias, out_dtype=x.dtype)
        out = out[:rows.size(0) - padding].reshape(*x.shape[:-1], self.out_features)
        return out + bias if bias is not None and fused_bias is None else out

    def forward(self, x):
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        if (x.is_cuda and self.mm_mode and x.numel() and self.in_features % 16 == 0
                and self.out_features % 16 == 0):
            return self._scaled_forward(x, bias)
        weight = (self.weight.to(x.dtype) * self.weight_scale).to(x.dtype)
        return F.linear(x, weight, bias)


def _pack(linear, weight, config):
    rotated = rotate_weight(weight, config.group_size)
    packed, scale = quantize_int8_rowwise(rotated)
    state = {"weight": packed, "weight_scale": scale}
    if linear.bias is not None:
        state["bias"] = linear.bias.detach().to(device=weight.device, dtype=config.compute_dtype)
    with torch.device("meta"):
        result = Int8ConvRotLinear(linear.in_features, linear.out_features,
                                   convrot_groupsize=config.group_size, bias=linear.bias is not None)
    result.load_state_dict(state, assign=True)
    return result


@torch.no_grad()
def prepare_dit(model, config, *, lora=None, device="cpu"):
    """Process one projection at a time, bounding temporary storage during loading."""
    pairs = _lora_pairs(lora or {}, model)
    device = torch.device(device)
    merge_device = device
    if pairs and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        merge_device = torch.device("cpu")  # T4 has no native BF16 matmul.
    paths = [path for path, layer in model.named_modules() if isinstance(layer, nn.Linear)]
    for path in paths:
        linear = model.get_submodule(path)
        weight = linear.weight
        if path in pairs:
            pair = pairs[path]
            weight = merge_lora_weight(weight.to(merge_device), pair["A"], pair["B"], config.lora_scale)
        weight = weight.to(device=device, dtype=config.compute_dtype)
        keep = any(fnmatchcase(path, p) or fnmatchcase(path, p + ".*") for p in config.keep_bf16_patterns)
        eligible = path.startswith("blocks.") and not keep
        if config.quant_mode == "int8_convrot" and eligible and linear.in_features % config.group_size == 0:
            model.set_submodule(path, _pack(linear, weight, config))
        elif config.quant_mode == "fp8_e4m3" and eligible and path.split(".")[1] != "35":
            model.set_submodule(path, FP8Linear(weight, linear.bias))
        else:
            linear.weight = nn.Parameter(weight, requires_grad=False)
    # Preserve FP32 quantization scales. Ada parameters, biases, RoPE buffers and
    # every other floating tensor from the mixed checkpoint use the compute dtype.
    for module in model.modules():
        if isinstance(module, (Int8ConvRotLinear, FP8Linear)):
            continue
        for name, param in module.named_parameters(recurse=False):
            if param.is_floating_point():
                setattr(module, name, nn.Parameter(param.to(device=device, dtype=config.compute_dtype),
                                                   requires_grad=False))
        for name, buf in module.named_buffers(recurse=False):
            if buf.is_floating_point():
                setattr(module, name, buf.to(device=device, dtype=config.compute_dtype))
    return model.to(device).eval()

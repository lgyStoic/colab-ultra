"""Per-output-channel weights and dynamic per-row INT8 activations for the DiT."""

import torch
from torch import nn
from torch.nn import functional as F

from shared_ops.convrot import Int8ConvRotLinear, quantize_int8_rowwise, rotate_weight


quantize_activation_rowwise = quantize_int8_rowwise


def quantize_weight_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quantized, scale = quantize_activation_rowwise(weight.detach())
    return quantized.contiguous(), scale.squeeze(-1).contiguous()


class Int8DynamicLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8DynamicLinear":
        if linear.bias is not None:
            raise ValueError("Int8DynamicLinear requires a bias-free linear layer")
        return cls(*quantize_weight_per_channel(linear.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_2d = x.reshape(-1, self.in_features)
        if (x_2d.is_cuda and x_2d.shape[0] > 16
                and self.in_features % 8 == 0 and self.out_features % 8 == 0):
            x_i8, x_scale = quantize_activation_rowwise(x_2d)
            # cuBLASLt expects the right operand in column-major order.
            acc = torch._int_mm(x_i8.contiguous(), self.weight.t())
            out = (acc.float() * (x_scale * self.weight_scale)).to(x.dtype)
        else:
            w_deq = (self.weight.float() * self.weight_scale[:, None]).to(x.dtype)
            out = F.linear(x_2d, w_deq)
        return out.reshape(*x.shape[:-1], self.out_features)


@torch.no_grad()
def quantize_dit_int8(dit: nn.Module, *, convrot=True, group_size=256) -> nn.Module:
    for block in dit.transformer_blocks:
        for parent in list(block.modules()):
            for name, linear in list(parent.named_children()):
                if not isinstance(linear, nn.Linear):
                    continue
                if linear.bias is not None:
                    raise ValueError("DiT INT8 quantization requires bias-free linear layers")
                weight = rotate_weight(linear.weight, group_size) if convrot else linear.weight
                weight, weight_scale = quantize_int8_rowwise(weight)
                with torch.device("meta"):
                    quantized = Int8ConvRotLinear(linear.in_features, linear.out_features, convrot=convrot,
                                                 convrot_groupsize=group_size)
                quantized.load_state_dict({"weight": weight, "weight_scale": weight_scale}, assign=True)
                setattr(parent, name, quantized)
    return dit

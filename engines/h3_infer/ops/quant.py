"""H3 compatibility for the shared INT8 ConvRot operator."""

import torch

from shared_ops import convrot as _convrot
from shared_ops.convrot import (
    Int8ConvRotLinear as _SharedInt8ConvRotLinear,
    _cublas_int8_matmul_triton_dequant,
    _get_cached_hadamard,
    _get_triton_kernels,
    _hadamard_cache,
    _hadamard_lock,
    _int8_convrot_linear_eager,
    _triton_dequant_int32,
    _triton_float_dtypes,
    _triton_int8_matmul_dequant,
    _triton_matmul_lock,
    _triton_quantize_rowwise,
    _validate_hadamard_size,
    _validate_int8_convrot_inputs,
    build_regular_hadamard,
    quantize_int8_rowwise,
    rotate_activation,
    rotate_weight,
)


@torch.library.custom_op("h3_infer::int8_convrot_linear", mutates_args=())
def _int8_convrot_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None,
    convrot: bool, convrot_groupsize: int,
) -> torch.Tensor:
    return _convrot._int8_convrot_linear(x, weight, weight_scale, bias, convrot, convrot_groupsize)


@_int8_convrot_linear.register_fake
def _int8_convrot_linear_fake(x, weight, weight_scale, bias, convrot, convrot_groupsize):
    return _convrot._int8_convrot_linear_fake(x, weight, weight_scale, bias, convrot, convrot_groupsize)


_int8_convrot_linear.register_autograd(
    _convrot._int8_convrot_linear_backward, setup_context=_convrot._int8_convrot_linear_setup_context,
)


def int8_convrot_linear(x, weight, weight_scale, bias=None, *,
                       convrot=True, convrot_groupsize=256, hadamard=None):
    if hadamard is None:
        return torch.ops.h3_infer.int8_convrot_linear(x, weight, weight_scale, bias, convrot, convrot_groupsize)
    return _convrot.int8_convrot_linear(x, weight, weight_scale, bias, convrot=convrot,
                                       convrot_groupsize=convrot_groupsize, hadamard=hadamard)


class Int8ConvRotLinear(_SharedInt8ConvRotLinear):
    def forward(self, x):
        return torch.ops.h3_infer.int8_convrot_linear(
            x, self.weight, self.weight_scale, self.bias, self.convrot, self.convrot_groupsize,
        )

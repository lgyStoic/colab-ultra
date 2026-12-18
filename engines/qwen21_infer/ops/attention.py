# Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense attention and exact block-causal prefill on [batch, sequence, head, dim]."""

from functools import lru_cache
from importlib import import_module

import torch
from torch.nn import functional as F


@lru_cache
def _kernel(backend):
    try:
        name = {"sageattention": "sageattn", "flash_attn": "flash_attn_func"}[backend]
        return getattr(import_module(backend), name, None)
    except (ImportError, OSError, RuntimeError):
        return None


@torch.compiler.assume_constant_result
def _available(backend):
    return _kernel(backend) is not None


def _sdpa(q, k, v, mask=None):
    result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                            v.transpose(1, 2), attn_mask=mask)
    return result.transpose(1, 2)


def _run_extension(backend, q, k, v):
    # A loadable wheel may still lack a kernel for this GPU's architecture.
    kernel = _kernel(backend)
    try:
        if backend == "sageattention":
            return kernel(q, k, v, tensor_layout="NHD", is_causal=False)
        return kernel(q, k, v, causal=False)
    except (ImportError, OSError, NotImplementedError):
        return _sdpa(q, k, v)
    except (RuntimeError, AssertionError) as error:
        unsupported = ("unsupported", "not supported", "not compiled", "only supports",
                       "no kernel image", "invalid device function")
        if any(message in str(error).lower() for message in unsupported):
            return _sdpa(q, k, v)
        raise


@torch.library.custom_op("qwen21_infer::sageattn_nhd", mutates_args=())
def _sageattn_nhd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _run_extension("sageattention", q.contiguous(), k.contiguous(), v.contiguous()).to(v.dtype).contiguous()


@_sageattn_nhd.register_fake
def _sageattn_fake(q, k, v):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def dense_attention(q, k, v, *, attn_mask=None, backend="auto"):
    """Attend from Sq queries over Sk keys. A boolean mask marks allowed keys."""
    if backend not in ("auto", "sageattention", "flash_attn", "sdpa"):
        raise ValueError(f"Unknown attention backend {backend!r}")
    if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.shape[0] != k.shape[0]
            or q.shape[2:] != k.shape[2:]):
        raise ValueError("Expected Q[B, Sq, H, D] and K/V[B, Sk, H, D]")
    if (attn_mask is None and backend != "sdpa" and q.is_cuda
            and q.dtype in (torch.float16, torch.bfloat16) and q.size(-1) in (64, 128)
            and torch.cuda.get_device_capability(q.device)[0] >= 8):
        if backend in ("auto", "sageattention") and _available("sageattention"):
            return _sageattn_nhd(q, k, v)
        if backend in ("auto", "flash_attn") and _available("flash_attn"):
            return _run_extension("flash_attn", q.contiguous(), k.contiguous(), v.contiguous())
    return _sdpa(q, k, v, attn_mask)


def prefix_segments(image_ids, prefix_len) -> list[tuple[int, int, bool]]:
    """Split prefix ids into (start, end, is_text) runs."""
    ids = image_ids[:prefix_len].tolist()
    segments = []
    start = 0
    for end in range(1, len(ids) + 1):
        if end == len(ids) or ids[end] != ids[start]:
            segments.append((start, end, ids[start] < 0))
            start = end
    return segments


def block_causal_sdpa_prefill(q, k, v, segments, key_valid=None):
    """Text sees its past. Each image sees its past and its entire spatial grid."""
    prefix_len = segments[-1][1] if segments else 0
    outputs = []
    for start, end, is_text in [*segments, (prefix_len, q.size(1), False)]:
        mask = None if key_valid is None else key_valid[:, None, None, :end].bool()
        if is_text:
            rows = torch.arange(start, end, device=q.device)
            causal = torch.arange(end, device=q.device) <= rows[:, None]
            mask = causal if mask is None else causal & mask
        outputs.append(dense_attention(q[:, start:end], k[:, :end], v[:, :end], attn_mask=mask, backend="sdpa"))
    return torch.cat(outputs, dim=1)


def build_flex_block_causal_mask(image_ids, key_valid, batch_size, device):
    """Build a block mask once per prefill, padding the final partial block."""
    from torch.nn.attention.flex_attention import create_block_mask

    length = image_ids.numel()
    padded = ((length + 127) // 128) * 128
    ids = F.pad(image_ids, (0, padded - length), value=-1)
    if key_valid is not None:
        key_valid = F.pad(key_valid.bool(), (0, padded - length), value=False)

    def allowed(batch, head, q, k):
        same_image = (ids[q] >= 0) & (ids[q] == ids[k])
        keep = ((q >= k) | same_image) & (q < length) & (k < length)
        return keep if key_valid is None else keep & key_valid[batch, k]

    return create_block_mask(allowed, batch_size, None, padded, padded, device=device)


def flex_block_causal_prefill(q, k, v, block_mask):
    from torch.nn.attention.flex_attention import flex_attention

    length = q.size(1)
    pad = (0, 0, 0, 0, 0, -length % 128)
    q, k, v = (F.pad(t, pad).transpose(1, 2) for t in (q, k, v))
    return flex_attention(q, k, v, block_mask=block_mask).transpose(1, 2)[:, :length]

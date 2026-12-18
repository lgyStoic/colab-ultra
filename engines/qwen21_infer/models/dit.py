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

"""Single-stream, block-causal Qwen-Image 2.1 diffusion transformer."""

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..config import QwenImage21DiTConfig
from ..ops.attention import (
    block_causal_sdpa_prefill, build_flex_block_causal_mask, dense_attention,
    flex_block_causal_prefill, prefix_segments,
)
from ..ops.quant import Int8ConvRotLinear
from ..runtime.compile import run_block

_IMG_TOKENS_PER_SLOT = 4


class QwenImage21KVLayerCache:
    """Per-layer KV cache for text and condition-image prefix tokens.

    Stores K and V projections (post-RoPE) for the prefix extracted during the first denoising step. Tensor format:
    ``(batch_size, num_prefix_tokens, num_heads, head_dim)``.
    """

    def __init__(self):
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def store(self, k: torch.Tensor, v: torch.Tensor):
        self.k = k
        self.v = v

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None:
            raise RuntimeError("KV cache has not been populated yet.")
        return self.k, self.v


class QwenImage21KVCache:
    """Container for all transformer blocks' prefix KV caches."""

    def __init__(self, num_layers: int):
        self.layer_caches = [QwenImage21KVLayerCache() for _ in range(num_layers)]

    def get_layer(self, layer_idx: int) -> QwenImage21KVLayerCache:
        return self.layer_caches[layer_idx]



def apply_rotary_emb_qwen(x, freqs_cis):
    pairs = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs_cis.unsqueeze(1)).flatten(3).type_as(x)


class QwenImage21TemporalTimesteps(nn.Module):
    r"""Sinusoidal timestep embedding. `cos` occupies the first half of the channels and `sin` the second."""

    def __init__(self, timestep_dim: int, max_period: int = 10000, time_factor: float = 1000.0):
        super().__init__()
        self.timestep_dim = timestep_dim
        self.time_factor = time_factor

        half = timestep_dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device="cpu") / half)
        self.freqs = freqs

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = self.time_factor * timestep.float()
        args = timestep[:, None] * self.freqs[None].to(timestep.device)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(timestep.dtype)


class QwenImage21TimestepProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.time_proj = QwenImage21TemporalTimesteps(256)
        self.timestep_embedder = nn.Sequential()
        self.timestep_embedder.add_module("linear_1", nn.Linear(256, embedding_dim, bias=False))
        self.timestep_embedder.add_module("act", nn.SiLU())
        self.timestep_embedder.add_module("linear_2", nn.Linear(embedding_dim, embedding_dim, bias=False))

    def forward(self, timestep, hidden_states):
        return self.timestep_embedder(self.time_proj(timestep).to(hidden_states.dtype))


class QwenImage21ZeroCenterRMSNorm(nn.Module):
    r"""
    RMSNorm whose learnable weight is stored zero-centered: the effective scale is `weight + 1`, computed in fp32.
    Checkpoints therefore store `scale - 1`.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        rrms = torch.rsqrt(torch.mean(hidden_states**2, dim=-1, keepdim=True) + self.eps)
        return (hidden_states * rrms * (self.weight.float() + 1)).to(input_dtype)


class QwenImage21TextProjection(nn.Module):
    def __init__(self, context_in_dim: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.text_norm = QwenImage21ZeroCenterRMSNorm(context_in_dim, eps=eps)
        self.in_layer = nn.Linear(context_in_dim, hidden_size, bias=False)
        self.act = nn.GELU(approximate="tanh")
        self.out_layer = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.text_norm(hidden_states)
        hidden_states = self.in_layer(hidden_states)
        hidden_states = self.act(hidden_states)
        return self.out_layer(hidden_states)

class QwenImage21SwiGLUFeedForward(nn.Module):
    def __init__(self, hidden_size: int, mlp_hidden_size: int, *, fused_gate_up=False):
        super().__init__()
        self.fused_gate_up = fused_gate_up
        if fused_gate_up:
            self.gate_up = nn.Linear(hidden_size, 2 * mlp_hidden_size, bias=False)
        else:
            self.proj = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.out = nn.Linear(mlp_hidden_size, hidden_size, bias=False)
        if not fused_gate_up:
            self.gate_layer = nn.Linear(hidden_size, mlp_hidden_size, bias=False)
        self.activation_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fused_gate_up:
            gate, up = self.gate_up(hidden_states).chunk(2, dim=-1)
        else:
            gate, up = self.gate_layer(hidden_states), self.proj(hidden_states)
        return self.out(self.activation_fn(gate) * up)


class QwenImage21AdaLayerNormContinuous(nn.Module):
    r"""
    Final adaptive norm. Scale only — this variant emits no shift, so `linear` maps to `embedding_dim` rather than `2 *
    embedding_dim`.
    """

    def __init__(self, embedding_dim: int, conditioning_embedding_dim: int, eps: float = 1e-6):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim, bias=False)
        self.norm = nn.LayerNorm(embedding_dim, eps, elementwise_affine=False, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning_embedding: torch.Tensor,
        target_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale = self.linear(self.silu(conditioning_embedding).to(hidden_states.dtype))
        scale = _select_modulation_rows(scale, target_token_mask)
        return self.norm(hidden_states) * (1 + scale)


def _select_modulation_rows(params: torch.Tensor, target_token_mask: torch.Tensor | None) -> torch.Tensor:
    r"""
    Broadcast per-sample modulation `params` over the token axis.

    With `causal_condition`, `params` holds `batch_size + 1` rows: rows `[0, batch_size)` come from the real timestep
    and the trailing row from `t = 0`. Text and condition-image tokens take the `t = 0` row, target-image tokens take
    their own sample's row.

    Args:
        params (`torch.Tensor`): `(batch_size, dim)` without `causal_condition`, else `(batch_size + 1, dim)`.
        target_token_mask (`torch.Tensor`, *optional*): `(seq_len,)` bool, `True` at target-image positions. `None`
            disables the split and every token uses its own sample's row.
    """
    if target_token_mask is None:
        return params.unsqueeze(1)
    real, zero = params[:-1].unsqueeze(1), params[-1:].unsqueeze(0)
    return torch.where(target_token_mask.view(1, -1, 1), real, zero)



class _HeadRMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        value = x.float()
        rrms = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps)
        return (value * rrms * self.weight.float()).to(x.dtype)


class QwenImage21Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, eps, backend):
        super().__init__()
        self.heads = heads
        self.backend = backend
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim, bias=False))
        self.norm_q = _HeadRMSNorm(dim_head, eps)
        self.norm_k = _HeadRMSNorm(dim_head, eps)

    def forward(self, hidden_states, rotary_emb, attention_mask, layer_cache,
                kv_cache_mode, cache_write_slice, segments, key_valid):
        query = self.to_q(hidden_states).unflatten(-1, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(-1, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(-1, (self.heads, -1))
        query = apply_rotary_emb_qwen(self.norm_q(query), rotary_emb)
        key = apply_rotary_emb_qwen(self.norm_k(key), rotary_emb)
        if kv_cache_mode == "extract":
            layer_cache.store(key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone())
        elif kv_cache_mode == "cached":
            prefix_k, prefix_v = layer_cache.get()
            key = torch.cat((prefix_k, key), dim=1)
            value = torch.cat((prefix_v, value), dim=1)

        if segments is not None:
            result = block_causal_sdpa_prefill(query, key, value, segments, key_valid)
        elif attention_mask is not None:
            result = flex_block_causal_prefill(query, key, value, attention_mask)
        else:
            mask = None if key_valid is None else key_valid[:, None, None, :]
            result = dense_attention(query, key, value, attn_mask=mask, backend=self.backend)
        return self.to_out(result.flatten(2))


class QwenImage21TransformerBlock(nn.Module):
    r"""
    Single-stream block. Modulation is not learned per block — the parent model computes one shared `modulation` tensor
    and every block slices its own scales and gates out of it.
    """

    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        mlp_ratio: int = 3,
        eps: float = 1e-6,
        backend: str = "auto",
        *,
        fused_gate_up=False,
    ):
        super().__init__()
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = QwenImage21Attention(dim=dim, heads=num_attention_heads, dim_head=attention_head_dim, eps=eps, backend=backend)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = QwenImage21SwiGLUFeedForward(dim, dim * mlp_ratio, fused_gate_up=fused_gate_up)

    def _modulate(
        self,
        hidden_states: torch.Tensor,
        mod_params: torch.Tensor,
        target_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale, gate = mod_params.chunk(2, dim=-1)
        scale = _select_modulation_rows(scale, target_token_mask)
        gate = _select_modulation_rows(gate, target_token_mask)
        return hidden_states * (1 + scale), gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        modulation: torch.Tensor,
        rotary_emb: torch.Tensor | None = None,
        attention_mask: object | None = None,
        target_token_mask: torch.Tensor | None = None,
        layer_cache: QwenImage21KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        cache_write_slice: slice | None = None,
        segments: list[tuple[int, int, bool]] | None = None,
        key_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mod1, mod2 = modulation.chunk(2, dim=-1)

        img_modulated, img_gate1 = self._modulate(self.img_norm1(hidden_states), mod1, target_token_mask)
        attn_output = self.attn(
            hidden_states=img_modulated,
            attention_mask=attention_mask,
            rotary_emb=rotary_emb,
            layer_cache=layer_cache,
            kv_cache_mode=kv_cache_mode,
            cache_write_slice=cache_write_slice,
            segments=segments,
            key_valid=key_valid,
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_output

        img_modulated2, img_gate2 = self._modulate(self.img_norm2(hidden_states), mod2, target_token_mask)
        hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)

        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)

        return hidden_states

class QwenImage21Rope(nn.Module):
    r"""
    3-axis (frame, height, width) rotary embedding over the joint text/image sequence.

    Text tokens advance a shared position on all three axes. Every image block freezes the frame axis at the position
    reached by the preceding text and lays its tokens out on a height/width grid centred on zero, so a block's spatial
    positions do not depend on where it sits in the sequence.
    """

    def __init__(self, theta: int, axes_dim: list[int]):
        super().__init__()
        self.theta = theta
        self.axes_dim = axes_dim

        pos_index = torch.arange(8192, device="cpu")
        neg_index = torch.arange(1024, device="cpu").flip(0) * -1 - 1
        self.freqs = [
            torch.cat([self.rope_params(pos_index, dim, theta), self.rope_params(neg_index, dim, theta)], dim=0)
            for dim in axes_dim
        ]

    def rope_params(self, index: torch.Tensor, dim: int, theta: int = 10000) -> torch.Tensor:
        freqs = torch.outer(index, 1.0 / torch.pow(theta, torch.arange(0, dim, 2, device=index.device).to(torch.float32).div(dim)))
        return torch.polar(torch.ones_like(freqs), freqs)

    def forward(
        self, img_shapes: list[tuple[int, int, int]], image_pad_mask: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        # Keep the master complex tables on CPU across meta initialization and dtype/device moves.
        image_pad_mask = image_pad_mask.cpu()

        frame_index, height_index, width_index = [], [], []
        image_height_index, image_width_index = [], []
        cursor, position = 0, 0
        total_len = image_pad_mask.shape[-1]
        is_image_token = image_pad_mask.tolist()

        for _, height, width in img_shapes:
            block_start = is_image_token.index(True, cursor)
            text_len = block_start - cursor
            frame_index.extend(range(position, position + text_len))
            position += text_len

            cursor = block_start + height * width
            frame_index.extend([position] * (height * width))
            position += max(height, width)

            image_height_index.extend([h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            image_width_index.extend([w for _ in range(height) for w in range(-(width - width // 2), width // 2)])

        if cursor < total_len:
            frame_index.extend(range(position, position + total_len - cursor))

        frame_index = torch.tensor(frame_index, dtype=torch.long, device="cpu")
        height_index = frame_index.clone()
        width_index = frame_index.clone()
        height_index[image_pad_mask] = torch.tensor(image_height_index, dtype=torch.long, device="cpu")
        width_index[image_pad_mask] = torch.tensor(image_width_index, dtype=torch.long, device="cpu")

        return torch.cat([self.freqs[0][frame_index], self.freqs[1][height_index], self.freqs[2][width_index]], dim=-1).to(device)



class QwenImage21DiT(nn.Module):
    """Predict joint sequence velocities, or just target velocities during cached decoding."""

    def __init__(self, config=None, *, attention_backend="auto", use_flex_attention=False,
                 quant_map: Mapping[str, Mapping] | None = None):
        super().__init__()
        self.config = cfg = config or QwenImage21DiTConfig()
        dim = cfg.num_attention_heads * cfg.attention_head_dim
        if sum(cfg.axes_dims_rope) != cfg.attention_head_dim or any(d % 2 for d in cfg.axes_dims_rope):
            raise ValueError("Even RoPE axis dimensions must sum to attention_head_dim")
        self.pos_embed = QwenImage21Rope(10000, cfg.axes_dims_rope)
        self.time_text_embed = QwenImage21TimestepProjEmbeddings(dim)
        self.txt_in = QwenImage21TextProjection(cfg.context_in_dim, dim, cfg.eps)
        self.img_in = nn.Linear(cfg.in_channels * cfg.patch_size**2, dim, bias=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 4 * dim, bias=False))
        quant_map = quant_map or {}
        fused_gate_up = any(name.endswith(".img_mlp.gate_up") for name in quant_map)
        self.transformer_blocks = nn.ModuleList([
            QwenImage21TransformerBlock(dim, cfg.num_attention_heads, cfg.attention_head_dim,
                                        cfg.mlp_ratio, cfg.eps, attention_backend, fused_gate_up=fused_gate_up)
            for _ in range(cfg.num_layers)
        ])
        self.norm_out = QwenImage21AdaLayerNormContinuous(dim, dim, cfg.eps)
        self.proj_out = nn.Linear(dim, cfg.patch_size**2 * cfg.out_channels, bias=False)
        self._block_runner = run_block
        self.use_flex_attention = use_flex_attention
        self.gradient_checkpointing = False
        for name, meta in quant_map.items():
            if meta.get("format") != "int8_tensorwise":
                raise ValueError(f"Unsupported quantization format for {name}: {meta.get('format')!r}")
            parent_name, _, child_name = name.rpartition(".")
            try:
                parent = self.get_submodule(parent_name)
                linear = parent.get_submodule(child_name)
            except AttributeError as exc:
                raise ValueError(f"Unknown quantized submodule {name!r}") from exc
            if not isinstance(linear, nn.Linear) or linear.bias is not None or not child_name:
                raise ValueError(f"Expected a bias-free linear projection at {name!r}")
            setattr(parent, child_name, Int8ConvRotLinear(
                linear.in_features, linear.out_features, convrot=meta.get("convrot", False),
                convrot_groupsize=meta.get("convrot_groupsize", 256), bias=False,
            ))

    def enable_gradient_checkpointing(self, enabled: bool = True):
        self.gradient_checkpointing = enabled

    @staticmethod
    def build_token_metadata(
        image_pad_mask: torch.Tensor, img_shapes: list[tuple[int, int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        Label every token of the joint sequence with the image block it belongs to.

        Block boundaries come from the token counts in `img_shapes`, not from runs of `True` in `image_pad_mask`: two
        condition images that happen to sit next to each other with no text between them form one run but must stay
        separate blocks, otherwise they would attend to each other bidirectionally.

        Args:
            image_pad_mask (`torch.Tensor`): `(seq_len,)` bool, `True` at image-token positions.
            img_shapes (`list[tuple[int, int, int]]`): Per-image `(frame, height, width)` in latent tokens, condition
                images first and the target image last.

        Returns:
            `tuple[torch.Tensor, torch.Tensor]`: `image_ids` `(seq_len,)` with `-1` at text positions and a unique id
            per image block, and `target_token_mask` `(seq_len,)` marking the target image's tokens.
        """
        image_positions = image_pad_mask.nonzero(as_tuple=True)[0]
        block_lengths = [math.prod(shape) for shape in img_shapes]
        if sum(block_lengths) != image_positions.numel():
            raise ValueError(
                f"img_shapes accounts for {sum(block_lengths)} image tokens but image_pad_mask marks "
                f"{image_positions.numel()}."
            )

        image_ids = torch.full_like(image_pad_mask, -1, dtype=torch.long)
        # Neuron cannot lower a tensor-repeats repeat_interleave, so build the ids from the Python block lengths.
        block_ids = torch.tensor(
            [block for block, length in enumerate(block_lengths) for _ in range(length)],
            device=image_pad_mask.device,
        )
        image_ids[image_positions] = block_ids

        target_token_mask = image_ids == len(img_shapes) - 1
        return image_ids, target_token_mask

    def forward(self, hidden_states, encoder_hidden_states, timestep, img_shapes, img_mask,
                encoder_hidden_states_mask=None, kv_cache=None, kv_cache_mode=None):
        """Expand VLM slots and return [B, sequence, out_channels] at timesteps in [0, 1]."""
        checkpoint_blocks = self.training and self.gradient_checkpointing
        if checkpoint_blocks and kv_cache is not None:
            raise ValueError("gradient_checkpointing is incompatible with kv_cache")
        if kv_cache is None and kv_cache_mode is not None:
            raise ValueError("kv_cache_mode requires a cache")
        if kv_cache is not None and (not self.config.causal_condition or kv_cache_mode not in ("extract", "cached")):
            raise ValueError("KV caching requires causal_condition and mode 'extract' or 'cached'")
        batch_size = hidden_states.shape[0]
        img_mask = img_mask.bool()
        if not torch.equal(img_mask, img_mask[:1].expand_as(img_mask)) or any(s != img_shapes[0] for s in img_shapes):
            raise ValueError("All samples must share the same image slot layout")
        target_tokens = math.prod(img_shapes[0][-1])
        if target_tokens <= 0 or target_tokens % _IMG_TOKENS_PER_SLOT:
            raise ValueError("The target must fill whole four-token image slots")
        repeats = torch.where(img_mask, _IMG_TOKENS_PER_SLOT, 1)[0]
        image_pad_mask = torch.repeat_interleave(img_mask[0], repeats)
        image_ids, target_token_mask = self.build_token_metadata(image_pad_mask, img_shapes[0])
        if not target_token_mask[-target_tokens:].all():
            raise ValueError("The target image slots must form the suffix")

        hidden_states = self.img_in(hidden_states)
        text = self.txt_in(encoder_hidden_states)
        empty_slots = text.new_zeros(batch_size, target_tokens // _IMG_TOKENS_PER_SLOT, text.size(-1))
        joint_hidden_states = torch.cat([text, empty_slots], dim=1).repeat_interleave(repeats, dim=1)
        joint_hidden_states[:, image_pad_mask] = hidden_states
        rotary_emb = self.pos_embed(img_shapes[0], image_pad_mask, device=hidden_states.device)

        timestep = timestep.to(hidden_states.dtype)
        modulation_mask = None
        if self.config.causal_condition:
            timestep = torch.cat([timestep, timestep.new_zeros(1)])
            modulation_mask = target_token_mask
        temb = self.time_text_embed(timestep, hidden_states)
        modulation = self.modulation(temb)
        key_valid = None
        if encoder_hidden_states_mask is not None:
            valid = encoder_hidden_states_mask.bool() | img_mask[:, :text.size(1)]
            valid = torch.cat([valid, valid.new_ones(batch_size, empty_slots.size(1))], dim=1)
            key_valid = valid.repeat_interleave(repeats, dim=1)

        prefix_len = image_pad_mask.numel() - target_tokens
        segments = block_mask = None
        if kv_cache_mode == "cached":
            joint_hidden_states = joint_hidden_states[:, prefix_len:]
            rotary_emb = rotary_emb[prefix_len:]
            modulation_mask = modulation_mask[prefix_len:]
        elif self.use_flex_attention:
            block_mask = build_flex_block_causal_mask(image_ids, key_valid, batch_size, hidden_states.device)
        else:
            segments = prefix_segments(image_ids, prefix_len)
        for i, block in enumerate(self.transformer_blocks):
            if checkpoint_blocks:
                joint_hidden_states = checkpoint(
                    block, joint_hidden_states, modulation, rotary_emb, block_mask, modulation_mask,
                    None, None, None, segments, key_valid, use_reentrant=False,
                )
                continue
            layer = kv_cache.get_layer(i) if kv_cache is not None else None
            joint_hidden_states = self._block_runner(
                block, joint_hidden_states, modulation, rotary_emb, block_mask, modulation_mask,
                layer, kv_cache_mode, slice(0, prefix_len), segments, key_valid,
            )
        return self.proj_out(self.norm_out(joint_hidden_states, temb, modulation_mask))

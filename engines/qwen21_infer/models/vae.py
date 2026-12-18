# Copyright 2026 The Qwen Team and The HuggingFace Team. All rights reserved.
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

"""Single-frame RGBA autoencoder adapted from AutoencoderKLQwenImage21."""

import torch
from torch import nn
from torch.nn import functional as F

from ..config import QwenImage21VAEConfig


class QwenImage21AvgDown3D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        factor_t,
        factor_s=1,
    ):
        super().__init__()
        factor = factor_t * factor_s * factor_s
        if in_channels * factor % out_channels != 0:
            raise ValueError(
                f"`in_channels` ({in_channels}) times the downsampling factor ({factor}) must be divisible by "
                f"`out_channels` ({out_channels})."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor
        self.group_size = in_channels * factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels_last = x.is_contiguous(memory_format=torch.channels_last_3d)
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)
        B, C, T, H, W = x.shape
        x = x.reshape(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6)
        x = x.reshape(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.reshape(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        out = x.mean(dim=2)
        return out.to(memory_format=torch.channels_last_3d) if channels_last else out


# Copied from diffusers.models.autoencoders.autoencoder_kl_wan.DupUp3D with DupUp3D->QwenImage21DupUp3D
class QwenImage21DupUp3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t,
        factor_s=1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert out_channels * self.factor % in_channels == 0
        self.repeats = out_channels * self.factor // in_channels

    def forward(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
        channels_last = x.is_contiguous(memory_format=torch.channels_last_3d)
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.reshape(
            x.size(0),
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            x.size(2),
            x.size(3),
            x.size(4),
        )
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
        out = x.reshape(
            x.size(0),
            self.out_channels,
            x.size(2) * self.factor_t,
            x.size(4) * self.factor_s,
            x.size(6) * self.factor_s,
        )
        if first_chunk:
            out = out[:, :, self.factor_t - 1:]
        return out.to(memory_format=torch.channels_last_3d) if channels_last else out


class QwenImage21CausalConv3d(nn.Conv2d):
    """Spatial convolution with the release's singleton frame dimension."""

    def forward(self, x):
        return super().forward(x.squeeze(2)).unsqueeze(2)


class QwenImage21RMS_norm(nn.Module):
    """RMS normalization with a channel-first broadcast scale for images or singleton frames."""

    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x) -> torch.Tensor:
        needs_fp32_normalize = x.dtype in (torch.float16, torch.bfloat16) or any(
            t in str(x.dtype) for t in ("float4_", "float8_")
        )
        normalized = F.normalize(x.float() if needs_fp32_normalize else x, dim=(1 if self.channel_first else -1)).to(
            x.dtype
        )

        return normalized * self.scale * self.gamma + self.bias


class QwenImage21Upsample(nn.Upsample):
    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class QwenImage21Resample(nn.Module):
    """Only the spatial path runs on the first frame. Temporal weights belong to the checkpoint."""

    def __init__(self, dim, mode, upsample_out_dim=None):
        super().__init__()
        if mode.startswith("upsample"):
            self.resample = nn.Sequential(
                QwenImage21Upsample(scale_factor=2, mode="nearest-exact"),
                nn.Conv2d(dim, upsample_out_dim or dim // 2, 3, padding=1),
            )
            if mode == "upsample3d":
                self.time_conv = QwenImage21CausalConv3d(dim, dim * 2, 1)
        elif mode.startswith("downsample"):
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
            if mode == "downsample3d":
                self.time_conv = QwenImage21CausalConv3d(dim, dim, 1)
        else:
            self.resample = nn.Identity()

    def forward(self, x):
        return self.resample(x.squeeze(2)).unsqueeze(2)


class QwenImage21ResidualBlock(nn.Module):
    """Two spatial convolutions with channel RMS normalization and a projected shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.nonlinearity = nn.SiLU()

        self.norm1 = QwenImage21RMS_norm(in_dim, images=False)
        self.conv1 = QwenImage21CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = QwenImage21RMS_norm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = QwenImage21CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = QwenImage21CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        residual = self.conv1(self.nonlinearity(self.norm1(x)))
        residual = self.conv2(self.dropout(self.nonlinearity(self.norm2(residual))))
        return residual + self.conv_shortcut(x)


class QwenImage21AttentionBlock(nn.Module):
    """Single-head bidirectional spatial attention in the bottleneck."""

    def __init__(self, dim):
        super().__init__()

        self.norm = QwenImage21RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x) -> torch.Tensor:
        identity = x
        batch_size, channels, time, height, width = x.size()

        x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * time, channels, height, width)
        x = self.norm(x)

        # compute query, key, value
        qkv = self.to_qkv(x)
        qkv = qkv.reshape(batch_size * time, 1, channels * 3, -1)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)

        # apply attention
        x = F.scaled_dot_product_attention(q, k, v)

        x = x.squeeze(1).permute(0, 2, 1).reshape(batch_size * time, channels, height, width)

        # output projection
        x = self.proj(x)

        # Reshape back: [(b*t), c, h, w] -> [b, c, t, h, w]
        x = x.view(batch_size, time, channels, height, width)
        x = x.permute(0, 2, 1, 3, 4)

        return x + identity


class QwenImage21MidBlock(nn.Module):
    """Apply spatial attention between residual blocks at the smallest resolution."""

    def __init__(self, dim: int, dropout: float = 0.0, num_layers: int = 1):
        super().__init__()

        resnets = [QwenImage21ResidualBlock(dim, dim, dropout)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(QwenImage21AttentionBlock(dim))
            resnets.append(QwenImage21ResidualBlock(dim, dim, dropout))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

    def forward(self, x):
        x = self.resnets[0](x)
        for attention, resnet in zip(self.attentions, self.resnets[1:]):
            x = resnet(attention(x))
        return x


class QwenImage21ResidualDownBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, num_res_blocks, temperal_downsample=False, down_flag=False):
        super().__init__()

        self.avg_shortcut = QwenImage21AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(QwenImage21ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = QwenImage21Resample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(self, x):
        shortcut = self.avg_shortcut(x)
        for block in self.resnets:
            x = block(x)
        if self.downsampler is not None:
            x = self.downsampler(x)
        return x + shortcut


class QwenImage21Encoder3d(nn.Module):
    """Encode singleton-frame images into posterior mean and log-variance channels."""

    def __init__(
        self,
        in_channels: int = 3,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(True, True, False),
        dropout=0.0,
        is_residual: bool = False,
    ):
        super().__init__()
        self.nonlinearity = nn.SiLU()

        dims = [dim * u for u in (1, *dim_mult)]
        scale = 1.0

        self.conv_in = QwenImage21CausalConv3d(in_channels, dims[0], 3, padding=1)

        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if is_residual:
                self.down_blocks.append(
                    QwenImage21ResidualDownBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                        down_flag=i != len(dim_mult) - 1,
                    )
                )
            else:
                for _ in range(num_res_blocks):
                    self.down_blocks.append(QwenImage21ResidualBlock(in_dim, out_dim, dropout))
                    if scale in attn_scales:
                        self.down_blocks.append(QwenImage21AttentionBlock(out_dim))
                    in_dim = out_dim

                if i != len(dim_mult) - 1:
                    mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                    self.down_blocks.append(QwenImage21Resample(out_dim, mode=mode))
                    scale /= 2.0

        self.mid_block = QwenImage21MidBlock(out_dim, dropout, num_layers=1)

        self.norm_out = QwenImage21RMS_norm(out_dim, images=False)
        self.conv_out = QwenImage21CausalConv3d(out_dim, z_dim, 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        return self.conv_out(self.nonlinearity(self.norm_out(x)))


class QwenImage21ResidualUpBlock(nn.Module):
    """Upsample residual features and add the duplicated-input shortcut."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        temperal_upsample: bool = False,
        up_flag: bool = False,
    ):
        super().__init__()

        if up_flag:
            self.avg_shortcut = QwenImage21DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temperal_upsample else 1,
                factor_s=2,
            )
        else:
            self.avg_shortcut = None

        resnets = []
        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(QwenImage21ResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim

        self.resnets = nn.ModuleList(resnets)

        if up_flag:
            upsample_mode = "upsample3d" if temperal_upsample else "upsample2d"
            self.upsampler = QwenImage21Resample(out_dim, mode=upsample_mode, upsample_out_dim=out_dim)
        else:
            self.upsampler = None

    def forward(self, x):
        shortcut = self.avg_shortcut(x, first_chunk=True) if self.upsampler is not None else None
        for block in self.resnets:
            x = block(x)
        return x if shortcut is None else self.upsampler(x) + shortcut


class QwenImage21UpBlock(nn.Module):
    """Non-residual decoder stage with optional spatial upsampling."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_res_blocks: int,
        dropout: float = 0.0,
        upsample_mode: str | None = None,
    ):
        super().__init__()

        resnets = []

        current_dim = in_dim
        for _ in range(num_res_blocks + 1):
            resnets.append(QwenImage21ResidualBlock(current_dim, out_dim, dropout))
            current_dim = out_dim

        self.resnets = nn.ModuleList(resnets)

        self.upsamplers = None
        if upsample_mode is not None:
            self.upsamplers = nn.ModuleList([QwenImage21Resample(out_dim, mode=upsample_mode)])

    def forward(self, x):
        for block in self.resnets:
            x = block(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class QwenImage21Decoder3d(nn.Module):
    """Decode a singleton latent frame through the reversed spatial pyramid."""

    def __init__(
        self,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_upsample=(False, True, True),
        dropout=0.0,
        out_channels: int = 3,
        is_residual: bool = False,
    ):
        super().__init__()

        self.nonlinearity = nn.SiLU()

        dims = [dim * u for u in (dim_mult[-1], *reversed(dim_mult))]

        self.conv_in = QwenImage21CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.mid_block = QwenImage21MidBlock(dims[0], dropout, num_layers=1)

        self.up_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if i > 0 and not is_residual:
                in_dim = in_dim // 2

            up_flag = i != len(dim_mult) - 1

            upsample_mode = None
            if up_flag and temperal_upsample[i]:
                upsample_mode = "upsample3d"
            elif up_flag:
                upsample_mode = "upsample2d"

            if is_residual:
                up_block = QwenImage21ResidualUpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    temperal_upsample=temperal_upsample[i] if up_flag else False,
                    up_flag=up_flag,
                )
            else:
                up_block = QwenImage21UpBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    num_res_blocks=num_res_blocks,
                    dropout=dropout,
                    upsample_mode=upsample_mode,
                )
            self.up_blocks.append(up_block)

        self.norm_out = QwenImage21RMS_norm(out_dim, images=False)
        self.conv_out = QwenImage21CausalConv3d(out_dim, out_channels, 3, padding=1)

    def forward(self, x):
        x = self.mid_block(self.conv_in(x))
        for block in self.up_blocks:
            x = block(x)
        return self.conv_out(self.nonlinearity(self.norm_out(x)))


def _patchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() != 5:
        raise ValueError(f"Invalid input shape: {x.shape}")
    channels_last = x.is_contiguous(memory_format=torch.channels_last_3d)
    # x shape: [batch_size, channels, frames, height, width]
    batch_size, channels, frames, height, width = x.shape

    # Ensure height and width are divisible by patch_size
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"Height ({height}) and width ({width}) must be divisible by patch_size ({patch_size})")

    # Reshape to [batch_size, channels, frames, height//patch_size, patch_size, width//patch_size, patch_size]
    x = x.reshape(batch_size, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size)

    # Rearrange to [batch_size, channels * patch_size * patch_size, frames, height//patch_size, width//patch_size]
    x = x.permute(0, 1, 6, 4, 2, 3, 5)
    out = x.reshape(batch_size, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size)

    return out.to(memory_format=torch.channels_last_3d) if channels_last else out


def _unpatchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() != 5:
        raise ValueError(f"Invalid input shape: {x.shape}")
    channels_last = x.is_contiguous(memory_format=torch.channels_last_3d)
    # x shape: [batch_size, (channels * patch_size * patch_size), frame, height, width]
    batch_size, c_patches, frames, height, width = x.shape
    channels = c_patches // (patch_size * patch_size)

    # Reshape to [b, c, patch_size, patch_size, f, h, w]
    x = x.reshape(batch_size, channels, patch_size, patch_size, frames, height, width)

    # Rearrange to [b, c, f, h * patch_size, w * patch_size]
    x = x.permute(0, 1, 4, 5, 3, 6, 2)
    out = x.reshape(batch_size, channels, frames, height * patch_size, width * patch_size)

    return out.to(memory_format=torch.channels_last_3d) if channels_last else out


class QwenImage21VAE(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or QwenImage21VAEConfig()
        common = dict(dim_mult=cfg.dim_mult, num_res_blocks=cfg.num_res_blocks,
                      attn_scales=cfg.attn_scales, dropout=cfg.dropout, is_residual=cfg.is_residual)
        self.encoder = QwenImage21Encoder3d(
            in_channels=cfg.in_channels, dim=cfg.base_dim, z_dim=2 * cfg.z_dim,
            temperal_downsample=cfg.temperal_downsample, **common,
        )
        self.quant_conv = QwenImage21CausalConv3d(2 * cfg.z_dim, 2 * cfg.z_dim, 1)
        self.post_quant_conv = QwenImage21CausalConv3d(cfg.z_dim, cfg.z_dim, 1)
        self.decoder = QwenImage21Decoder3d(
            out_channels=cfg.out_channels, dim=cfg.decoder_base_dim or cfg.base_dim, z_dim=cfg.z_dim,
            temperal_upsample=cfg.temperal_downsample[::-1], **common,
        )
        self._channels_last = False
        self.use_tiling = False
        self.tile_sample_min_height = self.tile_sample_min_width = 256
        self.tile_sample_stride_height = self.tile_sample_stride_width = 192

    def normalize_latents(self, z):
        mean = z.new_tensor(self.config.latents_mean).view(1, -1, 1, 1, 1)
        std = z.new_tensor(self.config.latents_std).view(1, -1, 1, 1, 1)
        return (z - mean) / std

    def denormalize_latents(self, z):
        mean = z.new_tensor(self.config.latents_mean).view(1, -1, 1, 1, 1)
        std = z.new_tensor(self.config.latents_std).view(1, -1, 1, 1, 1)
        return z * std + mean

    def _encode_tile(self, x):
        if self._channels_last and x.is_cuda:
            x = x.to(memory_format=torch.channels_last_3d)
        x = _patchify(x, self.config.patch_size or 1)
        return self.quant_conv(self.encoder(x))[:, :self.config.z_dim]

    def _decode_tile(self, z):
        if self._channels_last and z.is_cuda:
            z = z.to(memory_format=torch.channels_last_3d)
        return _unpatchify(self.decoder(self.post_quant_conv(z)), self.config.patch_size or 1)

    def encode_mode(self, x):
        """Encode the posterior mean from [B, 4, 1, H, W]."""
        if x.ndim != 5 or x.size(2) != 1:
            raise ValueError("Expected a single frame [B, C, 1, H, W]")
        if self.use_tiling and (x.size(-2) > self.tile_sample_min_height or x.size(-1) > self.tile_sample_min_width):
            return self.tiled_encode(x)
        return self._encode_tile(x)

    def decode(self, z):
        """Decode a single latent frame to RGBA in [-1, 1]."""
        if z.ndim != 5 or z.size(2) != 1:
            raise ValueError("Expected a single latent frame [B, C, 1, H, W]")
        scale = self.config.scale_factor_spatial
        if self.use_tiling and (z.size(-2) * scale > self.tile_sample_min_height
                                or z.size(-1) * scale > self.tile_sample_min_width):
            return self.tiled_decode(z)
        return self._decode_tile(z).clamp(-1, 1)

    def enable_channels_last(self, enabled: bool = True):
        self._channels_last = enabled
        if enabled:
            for module in self.modules():
                if isinstance(module, nn.Conv2d) and not module.weight.is_meta:
                    module.weight.data = module.weight.data.to(memory_format=torch.channels_last)

    def enable_tiling(self, tile_sample_min_height=None, tile_sample_min_width=None,
                      tile_sample_stride_height=None, tile_sample_stride_width=None):
        """Configure overlapping tiles in pixel units aligned to the latent grid."""
        height = self.tile_sample_min_height if tile_sample_min_height is None else tile_sample_min_height
        width = self.tile_sample_min_width if tile_sample_min_width is None else tile_sample_min_width
        sh = self.tile_sample_stride_height if tile_sample_stride_height is None else tile_sample_stride_height
        sw = self.tile_sample_stride_width if tile_sample_stride_width is None else tile_sample_stride_width
        if (not 0 < sh <= height or not 0 < sw <= width
                or any(v % self.config.scale_factor_spatial for v in (height, width, sh, sw))):
            raise ValueError("Tile sizes and strides must align to the latent grid with 0 < stride <= size")
        self.tile_sample_min_height, self.tile_sample_min_width = height, width
        self.tile_sample_stride_height, self.tile_sample_stride_width = sh, sw
        self.use_tiling = True

    @staticmethod
    def _blend(previous, tile, overlap, axis):
        extent = min(previous.size(axis), tile.size(axis), overlap)
        if extent:
            shape = [1] * tile.ndim
            shape[axis] = extent
            weight = (torch.arange(extent, device=tile.device, dtype=torch.float32) / extent).view(shape)
            left = previous.narrow(axis, previous.size(axis) - extent, extent)
            right = tile.narrow(axis, 0, extent)
            right.copy_((left * (1 - weight)).to(tile.dtype) + (right * weight).to(tile.dtype))

    def _tiled(self, x, *, decode):
        scale = self.config.scale_factor_spatial
        input_scale, output_scale = (scale, 1) if decode else (1, scale)
        transform = self._decode_tile if decode else self._encode_tile
        height, width = self.tile_sample_min_height, self.tile_sample_min_width
        sh, sw = self.tile_sample_stride_height, self.tile_sample_stride_width
        previous_row = []
        rows = []
        for y in range(0, x.size(-2), sh // input_scale):
            row = []
            for j, left in enumerate(range(0, x.size(-1), sw // input_scale)):
                tile = transform(x[..., y:y + height // input_scale, left:left + width // input_scale])
                if previous_row:
                    self._blend(previous_row[j], tile, (height - sh) // output_scale, -2)
                if row:
                    self._blend(row[-1], tile, (width - sw) // output_scale, -1)
                row.append(tile)
            rows.append(torch.cat([t[..., :sh // output_scale, :sw // output_scale] for t in row], dim=-1))
            previous_row = row
        return torch.cat(rows, dim=-2)

    def tiled_encode(self, x):
        return self._tiled(x, decode=False)

    def tiled_decode(self, z):
        return self._tiled(z, decode=True).clamp(-1, 1)

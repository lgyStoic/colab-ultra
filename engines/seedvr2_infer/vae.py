"""EMA VAE for single images in BCHW layout and RGB range [-1, 1]."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .config import SeedVR2Config
from .runtime.upstream import load_model

LATENT_SCALE = 0.9152


def _frame_conv(self, x, weight, bias):
    # Operate below the upstream causal padding / memory_state wrapper.
    frames = x.transpose(1, 2).flatten(0, 1)
    out = F.conv2d(frames, weight.squeeze(2), bias, self.stride[1:], self.padding[1:],
                   self.dilation[1:], self.groups)
    return out.unflatten(0, (x.size(0), x.size(2))).transpose(1, 2)


def patch_vae_t1_conv2d(model):
    """Fold frame-independent Conv3d kernels into Conv2d calls, retaining state keys."""
    for layer in model.modules():
        if (isinstance(layer, nn.Conv3d) and layer.kernel_size[0] == layer.stride[0] == 1
                and isinstance(layer.padding, tuple) and layer.padding[0] == 0 and layer.padding_mode == "zeros"):
            layer._conv_forward = MethodType(_frame_conv, layer)
    return model


class SeedVR2VAE:
    def __init__(self, model, config=None, *, device="cpu"):
        self.config = config or SeedVR2Config()
        self.device = torch.device(device)
        self.model = patch_vae_t1_conv2d(model.eval()).to(device=self.device, dtype=self.config.vae_dtype)

    @classmethod
    def from_checkpoint(cls, checkpoint, config=None, *, device="cpu"):
        return cls(load_model("vae", checkpoint), config, device=device)

    def _call(self, op, tensor, dtype):
        x = tensor.to(device=self.device, dtype=dtype)
        if op == "encode":
            return self.model.encode(x).latent * LATENT_SCALE
        return self.model.decode(x / LATENT_SCALE).sample

    @torch.inference_mode()
    def _run(self, op, tensor, channels):
        if tensor.ndim != 4 or tensor.size(1) != channels:
            raise ValueError(f"Expected BCHW input with {channels} channels for {op}")
        dtype = self.config.vae_dtype
        output = self._call(op, tensor, dtype)
        if torch.isfinite(output).all():
            return output
        if dtype == torch.float16 and self.config.vae_fp32_fallback:
            del output
            try:
                self.model.float()
                output = self._call(op, tensor, torch.float32)
                if torch.isfinite(output).all():
                    return output
            finally:
                self.model.to(dtype)
        raise FloatingPointError(f"SeedVR2 VAE {op} produced non-finite values")

    def encode(self, image):
        """Encode normalized RGB into scaled [B,16,H/8,W/8] conditioning latents."""
        return self._run("encode", image, 3)

    def decode(self, latent):
        """Undo latent scaling and decode to normalized RGB."""
        return self._run("decode", latent, 16)

"""Inference replacements for the pinned SeedVR2 packed-token transformer."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class FusedRMSNorm(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = source.weight
        self.normalized_shape = source.normalized_shape
        self.eps = source.eps

    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)


class FastAdaSingle(nn.Module):
    def __init__(self, source, context):
        super().__init__()
        self.layers = source.layers
        self.context = context
        for name, parameter in source.named_parameters(recurse=False):
            self.register_parameter(name, parameter)

    def _inputs(self, hid, emb, layer, hid_len):
        batch = emb.size(0)
        emb = emb.reshape(batch, -1, len(self.layers), 3)[:, :, self.layers.index(layer)]
        if hid_len is not None:
            uniform = (hid_len.numel() == 1 or self.context["shape_key"]
                       in self.context["uniform_shapes"])
            if uniform:
                hid = hid.reshape(batch, -1, hid.size(-1))
            else:
                emb = emb.repeat_interleave(hid_len, dim=0, output_size=hid.size(0))
        # Insert singleton axes between batch (or packed tokens) and channels.
        emb = emb.reshape(emb.size(0), *(1,) * (hid.ndim - 2), emb.size(1), 3)
        return hid, emb

    def ada_in(self, hid, emb, layer, hid_len):
        view, emb = self._inputs(hid, emb, layer, hid_len)
        scale = emb[..., 1] + getattr(self, f"{layer}_scale")
        shift = emb[..., 0] + getattr(self, f"{layer}_shift")
        return view.mul_(scale).add_(shift).reshape_as(hid)

    def ada_out(self, hid, emb, layer, hid_len):
        view, emb = self._inputs(hid, emb, layer, hid_len)
        gate = emb[..., 2] + getattr(self, f"{layer}_gate")
        return view.mul_(gate).reshape_as(hid)

    def forward(self, hid, emb, layer, mode, cache=None, branch_tag="", hid_len=None):
        if mode == "in":
            return self.ada_in(hid, emb, layer, hid_len)
        if mode == "out":
            return self.ada_out(hid, emb, layer, hid_len)
        raise NotImplementedError(mode)


def _rotate_pairs(x, cos, sin):
    width = cos.size(-1) * 2
    even, odd = x[..., :width:2], x[..., 1:width:2]
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return torch.cat((rotated.flatten(-2), x[..., width:]), dim=-1)


class FastNaRotaryEmbedding3d(nn.Module):
    def __init__(self, source, window_method, context):
        super().__init__()
        self.rope = source.rope  # Preserve the original state_dict path and buffers.
        self.get_freqs = source.get_freqs
        self.window_method = window_method
        self.context = context
        self.rope_cache = context["rope_cache"]

    def forward(self, q, k, shape, cache):
        shape_key = self.context["shape_key"]
        key = (self.window_method, shape_key)
        pair = self.rope_cache.get(key) if shape_key is not None else None
        if pair is None or pair[0].device != q.device or pair[0].dtype != q.dtype:
            freqs = cache("rope_freqs_3d", lambda: self.get_freqs(shape))
            # rotary_embedding_torch repeats each frequency for an adjacent pair.
            angles = freqs[:, None, ::2].to(device=q.device, dtype=torch.float32)
            pair = (angles.cos().to(q.dtype), angles.sin().to(q.dtype))
            if shape_key is not None:
                self.rope_cache[key] = pair
        return _rotate_pairs(q, *pair), _rotate_pairs(k, *pair)


def _block_forward(self, vid, txt, vid_shape, txt_shape, emb, cache):
    vid_len = cache("vid_len", lambda: vid_shape.prod(-1))
    txt_len = cache("txt_len", lambda: txt_shape.prod(-1))
    v_ada = self.ada.all if self.ada.shared_weights else self.ada.vid
    t_ada = self.ada.all if self.ada.shared_weights else self.ada.txt

    v, t = self.attn_norm(vid, txt)
    v, t = self.attn(v_ada.ada_in(v, emb, "attn", vid_len),
                     t_ada.ada_in(t, emb, "attn", txt_len), vid_shape, txt_shape, cache)
    vid = v_ada.ada_out(v, emb, "attn", vid_len) + vid
    txt = t_ada.ada_out(t, emb, "attn", txt_len) + txt
    v, t = self.mlp_norm(vid, txt)
    v, t = self.mlp(v_ada.ada_in(v, emb, "mlp", vid_len), t_ada.ada_in(t, emb, "mlp", txt_len))
    vid = v_ada.ada_out(v, emb, "mlp", vid_len) + vid
    txt = t_ada.ada_out(t, emb, "mlp", txt_len) + txt
    return vid, txt, vid_shape, txt_shape


def patch_fused_ops(model):
    context = getattr(model, "_seedvr2_attn_ctx", None)
    if context is None:
        context = model._seedvr2_attn_ctx = {"shape_key": None}
    context.setdefault("rope_cache", {})
    context.setdefault("uniform_shapes", set())
    for path, module in list(model.named_modules()):
        name = type(module).__name__
        if name == "NaMMSRTransformerBlock":
            module.forward = MethodType(_block_forward, module)
        elif name == "CustomRMSNorm":
            model.set_submodule(path, FusedRMSNorm(module).train(module.training))
        elif name == "AdaSingle":
            model.set_submodule(path, FastAdaSingle(module, context).train(module.training))
        elif name == "NaRotaryEmbedding3d":
            parent = model.get_submodule(path.rpartition(".")[0])
            rope = FastNaRotaryEmbedding3d(module, getattr(parent, "window_method", path), context)
            model.set_submodule(path, rope.train(module.training))
    return model

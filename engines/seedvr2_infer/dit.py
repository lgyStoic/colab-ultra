"""Single-step v-lerp inference with the upstream packed-token NaDiT interface."""
import torch

from .config import SeedVR2Config
from .ops.attention import patch_attention
from .ops.fusion import patch_fused_ops
from .ops.quant import prepare_dit
from .runtime.compile import compile_dit
from .runtime.upstream import load_model, resolve_upstream


class SeedVR2DiT:
    def __init__(self, model, positive_embedding, config=None, *, device="cpu"):
        self.config = config or SeedVR2Config()
        self.device = torch.device(device)
        self.model = model
        self.text = positive_embedding.to(device=device, dtype=self.config.compute_dtype)
        if self.text.ndim != 2 or self.text.size(1) != 5120:
            raise ValueError("Expected positive text embedding [tokens,5120]")

    @classmethod
    def from_checkpoint(cls, checkpoint, config=None, *, device="cpu", embedding_path=None):
        from safetensors.torch import load_file

        config = config or SeedVR2Config()
        model = load_model("dit", checkpoint)
        adapter = load_file(str(config.lora_path)) if config.lora_path else None
        prepare_dit(model, config, lora=adapter, device=device)
        patch_attention(model, config.attention_backend, device)
        patch_fused_ops(model)
        model = compile_dit(model, config.compile_mode)
        path = embedding_path or resolve_upstream() / "pos_emb.pt"
        return cls(model, torch.load(path, map_location="cpu", weights_only=True), config, device=device)

    @property
    def active_attention_backend(self):
        return getattr(self.model, "_seedvr2_attn_ctx", {}).get("active_backend", "sdpa")

    @torch.inference_mode()
    def denoise(self, latent, noise, *, t=1000.0):
        """One Euler endpoint at r=t/1000. At r=1 the starting sample is pure noise."""
        if latent.ndim != 4 or latent.size(1) != 16 or noise.shape != latent.shape:
            raise ValueError("Expected matching conditioning and noise tensors [B,16,H,W]")
        batch, _, h, w = latent.shape
        if h % 2 or w % 2 or not 0 <= t <= 1000:
            raise ValueError("Expected even latent dimensions and 0 <= t <= 1000")
        cond, eps = (x.to(self.text).movedim(1, -1) for x in (latent, noise))
        r = t / 1000
        x_t = eps if r == 1 else cond.lerp(eps, r)
        vid = torch.cat((x_t, cond, torch.ones_like(cond[..., :1])), dim=-1)
        ctx = getattr(self.model, "_seedvr2_attn_ctx", None)
        if ctx is not None:
            shape_key = (batch, h, w, self.text.size(0))
            ctx["shape_key"] = shape_key
            ctx.setdefault("uniform_shapes", set()).add(shape_key)
            # Both streams are packed from rectangular batches of identical size.
            ctx.setdefault("uniform_shapes", set()).add(ctx["shape_key"])
        try:
            output = self.model(
                vid=vid.reshape(-1, 33), vid_shape=torch.tensor([[1, h, w]], device=self.device).repeat(batch, 1),
                txt=self.text.repeat(batch, 1),
                txt_shape=torch.full((batch, 1), self.text.size(0), device=self.device, dtype=torch.long),
                timestep=torch.full((batch,), t, device=self.device, dtype=torch.float32),
            )
        finally:
            if ctx is not None:
                ctx["shape_key"] = None
        return (x_t - r * output.vid_sample.reshape_as(x_t)).movedim(-1, 1).contiguous()

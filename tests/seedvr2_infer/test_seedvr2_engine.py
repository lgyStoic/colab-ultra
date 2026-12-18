"""CPU contracts for SeedVR2's checkpoint, packed-token and tiled image interfaces."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
torch = pytest.importorskip("torch")
from torch import nn

from colab_ultra.remote import tiling

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engines"))
from seedvr2_infer import SeedVR2Config, SeedVR2DiT, SeedVR2VAE
from seedvr2_infer.ops.attention import BucketedVarlenAttention, SageVarlen, patch_attention
from seedvr2_infer.ops.fusion import FastAdaSingle, FastNaRotaryEmbedding3d, FusedRMSNorm, patch_fused_ops
from seedvr2_infer.ops.quant import FP8Linear, prepare_dit
from seedvr2_infer.runtime import upstream
from seedvr2_infer.runtime.compile import compile_dit, configure_compile_cache
from seedvr2_infer.vae import LATENT_SCALE, patch_vae_t1_conv2d
from shared_ops.convrot import Int8ConvRotLinear, quantize_int8_rowwise, rotate_weight


@pytest.mark.parametrize("method", ["linear", "cosine"])
@pytest.mark.parametrize("size,overlap", [(8, 4), (8, 0), (32, 5), (8, 7)])
def test_tiling_identity_and_shared_noise(method, size, overlap):
    grid = tiling.GridSpec(9, 19, size, overlap)
    field = tiling.SpatialNoise((1, 3, 9, 19), 42)
    pieces = list(tiling.extract_tiles(field.tensor, grid))
    for spec, piece in zip(grid.tiles(), pieces, strict=True):
        torch.testing.assert_close(piece, field.tile(spec))
    torch.testing.assert_close(tiling.blend_tiles(pieces, grid, method=method), field.tensor)
    assert torch.equal(field.tensor, tiling.SpatialNoise(field.tensor.shape, 42).tensor)


def test_feather_profile_and_tile_count():
    grid = tiling.GridSpec(1, 9, 6, 3)
    tiles = [torch.zeros(1, 6), torch.ones(1, 6)]
    linear = tiling.blend_tiles(tiles, grid, method="linear")
    cosine = tiling.blend_tiles(tiles, grid, method="cosine")
    torch.testing.assert_close(linear[0], torch.tensor([0, 0, 0, .25, .5, .75, 1, 1, 1]))
    assert 0 < cosine[0, 3] < .25 and .75 < cosine[0, 5] < 1
    with pytest.raises(ValueError):
        tiling.blend_tiles(tiles[:1], grid)
    with pytest.raises(ValueError):
        tiling.GridSpec(4, 4, 4, 4)


def test_global_grading_matches_per_channel_moments():
    x = torch.arange(60).float().reshape(1, 3, 4, 5)
    reference = x * 2.5 + 17
    stats = tiling.color_stats(reference)
    torch.testing.assert_close(tiling.apply_global_grading(x, stats), reference)
    torch.testing.assert_close(tiling.apply_global_grading(x, stats, 0), x)
    assert tiling.apply_global_grading(torch.zeros_like(x), stats).isfinite().all()


def mixed_dit():
    model = nn.Module()
    model.blocks = nn.ModuleList(nn.Identity() for _ in range(36))
    for i in (0, 35):
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.proj_out = nn.ModuleDict({"vid": nn.Linear(256, 16)})
        block.norm = nn.LayerNorm(16)
        block.ada = nn.Parameter(torch.randn(16))
        block.odd = nn.Linear(13, 16)
        model.blocks[i] = block
    model.emb_in = nn.Linear(256, 8)
    model.txt_in = nn.Linear(256, 8)
    model.vid_in = nn.Linear(256, 8)
    model.vid_out = nn.Linear(256, 8)
    model.register_buffer("freqs", torch.randn(16))
    model.register_buffer("ids", torch.arange(3))
    return model.to(torch.float8_e4m3fn).eval()


@pytest.mark.parametrize("mode", ["none", "int8_convrot"])
def test_load_mixed_weights_and_merge_lora_before_rotation(mode):
    torch.manual_seed(3)
    model = mixed_dit()
    model.blocks[35].half()
    paths = [f"blocks.{i}.attn.proj_out.vid" for i in (0, 35)]
    a, b = torch.randn(32, 256).bfloat16() / 16, torch.randn(16, 32).bfloat16() / 16
    adapter, reference = {}, {}
    for p in paths:
        adapter[f"diffusion_model.{p}.lora_A.weight"] = a
        adapter[f"diffusion_model.{p}.lora_B.weight"] = b
        reference[p] = model.get_submodule(p).weight.bfloat16() + (b @ a) * .75
    old_bias = model.get_submodule(paths[0]).bias.bfloat16()
    prepare_dit(model, SeedVR2Config(quant_mode=mode, lora_scale=.75), lora=adapter)
    first = model.get_submodule(paths[0])
    last = model.get_submodule(paths[1])
    assert isinstance(last, nn.Linear) and last.weight.dtype == torch.bfloat16
    torch.testing.assert_close(last.weight, reference[paths[1]])
    torch.testing.assert_close(first.bias, old_bias)
    assert model.ids.dtype == torch.int64
    if mode == "int8_convrot":
        assert isinstance(first, Int8ConvRotLinear)
        expected, scale = quantize_int8_rowwise(rotate_weight(reference[paths[0]], 256))
        torch.testing.assert_close(first.weight, expected)
        torch.testing.assert_close(first.weight_scale, scale)
        x = torch.randn(4, 256).bfloat16()
        torch.testing.assert_close(first(x), nn.functional.linear(x, reference[paths[0]], old_bias), atol=.06, rtol=.04)
    else:
        torch.testing.assert_close(first.weight, reference[paths[0]])
    for name, tensor in model.state_dict().items():
        if tensor.is_floating_point():
            assert tensor.dtype == (torch.float32 if name.endswith("weight_scale") else torch.bfloat16), name
    for module in (model.txt_in, model.emb_in, model.vid_in, model.vid_out, model.blocks[0].odd):
        assert isinstance(module, nn.Linear)


def test_incomplete_lora_is_rejected_before_packing():
    model = mixed_dit()
    with pytest.raises(ValueError, match="Incomplete"):
        prepare_dit(model, SeedVR2Config(), lora={"blocks.0.odd.lora_A.weight": torch.ones(4, 13)})
    assert model.emb_in.weight.dtype == torch.float8_e4m3fn


class CausalConv(nn.Conv3d):
    def forward(self, x, *, memory_state):
        assert memory_state == "disabled"
        return super().forward(x)


@pytest.mark.parametrize("frames", [1, 3])
def test_frame_conv_preserves_groups_padding_stride_and_causal_signature(frames):
    conv = CausalConv(4, 6, (1, 3, 3), stride=(1, 2, 1), padding=(0, 1, 2), dilation=(1, 1, 2), groups=2)
    temporal = nn.Conv3d(1, 1, 3, padding=1)
    model = nn.ModuleList([conv, temporal])
    x = torch.randn(2, 4, frames, 8, 8)
    expected = conv(x, memory_state="disabled")
    patch_vae_t1_conv2d(model)
    assert conv._conv_forward.__name__ == "_frame_conv"
    assert "_conv_forward" not in temporal.__dict__
    torch.testing.assert_close(conv(x, memory_state="disabled"), expected)


class FiniteVAE(nn.Module):
    def __init__(self, broken=()):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))
        self.broken = broken
        self.dtypes = []

    def _output(self, x):
        self.dtypes.append(x.dtype)
        assert self.bias.dtype == x.dtype
        return x * float("nan") if x.dtype in self.broken else x

    def encode(self, x):
        return SimpleNamespace(latent=self._output(x[:, :1].repeat(1, 16, 1, 1)))

    def decode(self, x):
        return SimpleNamespace(sample=self._output(x[:, :3]))


@pytest.mark.parametrize("op,channels,factor", [("encode", 3, LATENT_SCALE), ("decode", 16, 1 / LATENT_SCALE)])
def test_vae_retries_fp16_and_restores_precision(op, channels, factor):
    model = FiniteVAE((torch.float16,))
    vae = SeedVR2VAE(model)
    out = getattr(vae, op)(torch.ones(1, channels, 2, 2))
    torch.testing.assert_close(out, torch.full_like(out, factor))
    assert model.dtypes == [torch.float16, torch.float32] and model.bias.dtype == torch.float16


@pytest.mark.parametrize("fallback", [True, False])
def test_vae_nonfinite_failure(fallback):
    model = FiniteVAE((torch.float16, torch.float32))
    vae = SeedVR2VAE(model, SeedVR2Config(vae_fp32_fallback=fallback))
    with pytest.raises(FloatingPointError):
        vae.decode(torch.zeros(1, 16, 2, 2))
    assert model.bias.dtype == torch.float16 and len(model.dtypes) == 1 + fallback


@pytest.mark.parametrize("t", [1000., 400.])
def test_dit_single_step_packed_inputs_and_endpoint(t):
    text = torch.randn(5, 5120)
    latent = torch.randn(2, 16, 4, 6)
    eps = torch.randn_like(latent)
    start = latent.lerp(eps, t / 1000)
    velocity = torch.randn_like(eps)

    def forward(vid, txt, vid_shape, txt_shape, timestep):
        assert vid_shape.tolist() == [[1, 4, 6]] * 2 and txt_shape.tolist() == [[5]] * 2
        assert timestep.tolist() == [t, t]
        torch.testing.assert_close(txt, text.repeat(2, 1))
        packed = vid.reshape(2, 4, 6, 33).movedim(-1, 1)
        torch.testing.assert_close(packed[:, :16], start)
        torch.testing.assert_close(packed[:, 16:32], latent)
        assert torch.all(packed[:, 32] == 1)
        return SimpleNamespace(vid_sample=velocity.movedim(1, -1).reshape(-1, 16))

    dit = SeedVR2DiT(forward, text, SeedVR2Config(compute_dtype=torch.float32))
    torch.testing.assert_close(dit.denoise(latent, eps, t=t), start - t / 1000 * velocity)


def test_compile_regions_and_cache(tmp_path, monkeypatch):
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        monkeypatch.setenv(name, "previous")
    configure_compile_cache(tmp_path)
    import os
    assert all(Path(os.environ[name]).is_dir() for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"))
    model = nn.Module()
    model.blocks = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2), nn.Identity()])
    compiled = Mock(side_effect=lambda fn, **kw: fn)
    monkeypatch.setattr(torch, "compile", compiled)
    assert compile_dit(model) is model and compiled.call_count == 2
    assert all(c.kwargs["dynamic"] for c in compiled.call_args_list)
    assert torch._dynamo.config.cache_size_limit >= 64
    assert torch._dynamo.config.accumulated_cache_size_limit >= 256
    assert not torch._inductor.config.coordinate_descent_tuning


@pytest.fixture
def fusion_upstream(monkeypatch):
    if not (upstream.REFERENCE / "configs_7b/main.yaml").is_file():
        pytest.skip("Pinned upstream reference is unavailable")
    monkeypatch.syspath_prepend(str(upstream.REFERENCE))
    pytest.importorskip("rotary_embedding_torch")
    pytest.importorskip("diffusers")
    from src.common.cache import Cache
    from src.models.dit_7b.modulation import AdaSingle
    from src.models.dit_7b.normalization import CustomRMSNorm
    from src.models.dit_7b.rope import NaRotaryEmbedding3d
    return SimpleNamespace(ada=AdaSingle, norm=CustomRMSNorm, rope=NaRotaryEmbedding3d, cache=Cache)


@pytest.mark.parametrize("affine", [True, False])
def test_fused_rmsnorm_preserves_parameter_and_axes(fusion_upstream, affine):
    source = fusion_upstream.norm((2, 8), eps=3e-4, elementwise_affine=affine)
    fused = patch_fused_ops(nn.Sequential(source))[0]
    assert isinstance(fused, FusedRMSNorm) and fused.weight is source.weight
    assert fused.eps == source.eps and fused.normalized_shape == source.normalized_shape
    x = torch.randn(5, 2, 8)
    torch.testing.assert_close(fused(x), source(x), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("lengths", [None, [6], [3, 3], [1, 5]])
def test_fast_ada_matches_upstream_in_place(fusion_upstream, monkeypatch, lengths):
    source = fusion_upstream.ada(8, 48, ["attn", "mlp"])
    model = patch_fused_ops(nn.Sequential(source))
    fused = model[0]
    assert isinstance(fused, FastAdaSingle) and fused.layers == source.layers
    assert dict(fused.named_parameters()).keys() == dict(source.named_parameters()).keys()
    assert all(p is source.get_parameter(n) for n, p in fused.named_parameters())
    batch = 2 if lengths is None else len(lengths)
    hid = torch.randn((batch, 3, 8) if lengths is None else (sum(lengths), 8))
    emb = torch.randn(batch, 48)
    lens = None if lengths is None else torch.tensor(lengths)
    ctx = model._seedvr2_attn_ctx
    ctx["shape_key"] = tuple(lengths or ())
    if lengths == [3, 3]:
        ctx["uniform_shapes"].add(ctx["shape_key"])
    for layer in fused.layers:
        for mode in ("in", "out"):
            expected = source(hid.clone(), emb, layer, mode, hid_len=lens)
            x = hid.clone()
            with monkeypatch.context() as mp:
                if lengths != [1, 5]:
                    mp.setattr(torch.Tensor, "repeat_interleave", Mock(side_effect=AssertionError))
                    mp.setattr(torch, "repeat_interleave", Mock(side_effect=AssertionError))
                for name in ("item", "cpu", "tolist"):
                    mp.setattr(torch.Tensor, name, Mock(side_effect=AssertionError))
                actual = fused(x, emb, layer, mode, hid_len=lens)
            assert actual.data_ptr() == x.data_ptr()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_rope_shares_cached_pairs_across_blocks_without_resync(fusion_upstream, monkeypatch):
    model = nn.ModuleList(nn.Module() for _ in range(3))
    for block, method in zip(model, ("shifted", "shifted", "regular")):
        block.window_method = method
        block.rope = fusion_upstream.rope(32)
    original = model[0].rope
    shape = torch.tensor([[1, 2, 3], [1, 3, 2]])
    q, k = torch.randn(2, 12, 2, 64)
    cache = fusion_upstream.cache(disable=True)
    expected = original(q, k, shape, cache)
    keys = model.state_dict().keys()
    patch_fused_ops(model)
    assert keys == model.state_dict().keys()
    assert all(isinstance(b.rope, FastNaRotaryEmbedding3d) for b in model)
    ctx = model._seedvr2_attn_ctx
    ctx["shape_key"] = (2, 4, 6, 10)
    for block in (model[0], model[2]):
        torch.testing.assert_close(block.rope(q, k, shape, cache), expected, rtol=0, atol=1e-5)
    assert len(ctx["rope_cache"]) == 2
    with monkeypatch.context() as mp:
        for name in ("tolist", "cos", "sin"):
            mp.setattr(torch.Tensor, name, Mock(side_effect=AssertionError))
        actual = model[1].rope(q, k, shape.clone(), cache)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
    ctx["shape_key"] = (2, 6, 4, 10)
    other = shape[:, [0, 2, 1]]
    torch.testing.assert_close(model[1].rope(q, k, other, cache), original(q, k, other, cache), rtol=0, atol=1e-5)


def test_fp8_packs_merged_weight_and_preserves_precision_exceptions():
    model = mixed_dit()
    path = "blocks.0.attn.proj_out.vid"
    source = model.get_submodule(path)
    a, b = torch.randn(2, 256).bfloat16(), torch.randn(16, 2).bfloat16()
    merged = source.weight.bfloat16() + (b @ a) * .25
    adapter = {path + ".lora_A.weight": a, path + ".lora_B.weight": b}
    config = SeedVR2Config(quant_mode="fp8_e4m3", keep_bf16_patterns=("*.odd",), lora_scale=.25)
    prepare_dit(model, config, lora=adapter)
    packed = model.get_submodule(path)
    assert isinstance(packed, FP8Linear)
    assert packed.weight.dtype == torch.float8_e4m3fn and packed.weight.is_contiguous()
    assert packed.weight.shape == (16, 256) and packed.weight_scale.dtype == torch.float32
    scale = merged.float().abs().max() / 448
    torch.testing.assert_close(packed.weight_scale.squeeze(), scale)
    expected = (merged.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    x = torch.randn(2, 3, 256).bfloat16()
    torch.testing.assert_close(packed(x), nn.functional.linear(x, expected.bfloat16(), source.bias.bfloat16()))
    for dense in (model.blocks[0].odd, model.blocks[35].attn.proj_out.vid, model.vid_out):
        assert isinstance(dense, nn.Linear) and dense.weight.dtype == torch.bfloat16


@torch.inference_mode()
def test_compiled_blocks_share_ada_graph_and_match_upstream(fusion_upstream):
    from src.models.dit_7b.nablocks.mmsr_block import NaMMSRTransformerBlock
    from src.models.dit_7b.normalization import get_norm_layer
    from torch._dynamo.testing import CompileCounter

    class PairAttention(nn.Module):
        # Isolate the compiled modulation/residual path from upstream window indexing.
        def forward(self, v, t, vid_shape, txt_shape, cache):
            return v.sin(), t.cos()

    norm = get_norm_layer("fusedrms")
    blocks = nn.ModuleList()
    for _ in range(2):
        block = NaMMSRTransformerBlock(
            vid_dim=16, txt_dim=16, emb_dim=96, heads=1, head_dim=16, expand_ratio=2,
            norm=norm, norm_eps=1e-5, ada=fusion_upstream.ada, qk_bias=False, qk_rope=False,
            qk_norm=norm, shared_qkv=False, shared_mlp=False, mlp_type="normal",
            window=(1, 2, 2), window_method="720pwin_by_size_bysize",
        )
        block.attn = PairAttention()
        blocks.append(block)
    args = (torch.randn(8, 16), torch.randn(6, 16), torch.tensor([[1, 2, 2]] * 2),
            torch.tensor([[3]] * 2), torch.randn(2, 96), fusion_upstream.cache(disable=True))
    expected = [block(*args) for block in blocks]
    model = nn.Module()
    model.blocks = blocks
    patch_fused_ops(model)
    ctx = model._seedvr2_attn_ctx
    ctx["shape_key"] = (2, 4, 4, 3)
    ctx["uniform_shapes"].add(ctx["shape_key"])
    counter = CompileCounter()
    compile_dit(model, fullgraph=True, backend=counter)
    for block, ref in zip(blocks, expected):
        torch.testing.assert_close(block(*args), ref, atol=1e-5, rtol=1e-5)
    assert counter.frame_count == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fp8_cuda_scaled_mm_matches_dequantized_inputs():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 requires SM 8.9 or later")
    weight = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    layer = FP8Linear(weight, weight[:, 0].contiguous())
    assert layer.mm_mode in ("rowwise", "tensorwise")
    x = torch.randn(17, 256, device="cuda", dtype=weight.dtype)
    peak = x.abs().float().amax(1, keepdim=True) if layer.mm_mode == "rowwise" else x.abs().float().amax()
    scale = peak.clamp_min(1e-12) / 448
    x_ref = (x.float() / scale).clamp(-448, 448).to(layer.weight.dtype).float() * scale
    ref = nn.functional.linear(x_ref, layer.weight.float() * layer.weight_scale, layer.bias.float())
    torch.testing.assert_close(layer(x), ref.bfloat16(), atol=0.03, rtol=0.01)


@pytest.mark.parametrize("mode", ["rowwise", "tensorwise"])
def test_fp8_scaled_mm_layout_padding_and_bias(mode, monkeypatch):
    from seedvr2_infer.ops import quant
    monkeypatch.setattr(quant, "_fp8_mm_mode", lambda *args: mode)
    layer = FP8Linear(torch.randn(32, 16), torch.randn(32))
    x = torch.randn(1, 17, 16).half()
    x[:, 0] = 0

    def scaled_mm(a, b, scale_a, scale_b, *, bias, out_dtype):
        assert a.shape == (32, 16) and b.shape == (16, 32)
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        assert a.is_contiguous() and b.t().is_contiguous()
        assert scale_a.shape == ((32, 1) if mode == "rowwise" else (1, 1))
        assert scale_b.shape == ((1, 32) if mode == "rowwise" else (1, 1))
        assert out_dtype == bias.dtype == x.dtype
        assert not a[17:].float().count_nonzero()
        return ((a.float() * scale_a) @ (b.float() * scale_b) + bias).to(out_dtype)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    out = layer._scaled_forward(x, layer.bias.to(x.dtype))
    assert out.shape == (1, 17, 32)
    peak = x.float().abs().amax(dim=-1, keepdim=True) if mode == "rowwise" else x.float().abs().max()
    scale = peak.clamp_min(1e-12) / 448
    quant_x = (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    ref = nn.functional.linear(quant_x, layer.weight.float() * layer.weight_scale, layer.bias.half().float())
    torch.testing.assert_close(out, ref.half())


def test_fp8_sm89_probes_once_and_falls_back_to_tensor_scales(monkeypatch):
    from seedvr2_infer.ops.quant import _fp8_mm_mode

    def scaled_mm(a, b, scale_a, scale_b, **kwargs):
        if scale_a.numel() > 1:
            raise RuntimeError("Rowwise scaling unsupported on this device")

    probe = Mock(side_effect=scaled_mm)
    monkeypatch.setattr(torch, "_scaled_mm", probe)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    # Exercise the real loader's probe and memoization with host allocations.
    def allocate_on_cpu(factory):
        return lambda *args, device, **kwargs: factory(*args, **kwargs)
    monkeypatch.setattr(torch, "zeros", allocate_on_cpu(torch.zeros))
    monkeypatch.setattr(torch, "ones", allocate_on_cpu(torch.ones))
    _fp8_mm_mode.cache_clear()
    try:
        for _ in range(2):
            assert _fp8_mm_mode(torch.device("cuda:0"), torch.bfloat16) == "tensorwise"
        assert [call.args[2].shape for call in probe.call_args_list] == [(32, 1), (1, 1)]
    finally:
        _fp8_mm_mode.cache_clear()


def test_attention_keeps_sdpa_on_t4_and_falls_back_for_missing_kernel(monkeypatch):
    fallback = nn.Identity()
    block = SimpleNamespace(attn=SimpleNamespace(attn=fallback, window_method="720pwin_by_size_bysize"))
    model = SimpleNamespace(blocks=[block])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    patch_attention(model, "sageattention", "cuda")
    assert isinstance(block.attn.attn, BucketedVarlenAttention)
    assert block.attn.attn.fallback is fallback and fallback.attention_mode == "sdpa"
    assert block.attn.attn.active_backend == "sdpa"
    wrapper = SageVarlen(Mock(side_effect=RuntimeError("no kernel image")), fallback)
    x = torch.ones(4)
    assert wrapper(x) is x
    wrapper.kernel.side_effect = RuntimeError("out of memory")
    with pytest.raises(RuntimeError, match="out of memory"):
        wrapper(x)


def test_bucketed_varlen_attention_matches_loop_and_caches_without_resync():
    from torch.nn import functional as F

    torch.manual_seed(0)
    lengths = [5, 8, 5, 11, 8]
    cu = torch.tensor([0, 5, 13, 18, 29, 37], dtype=torch.int32)
    total, heads, dim = int(cu[-1]), 4, 16
    q = torch.randn(total, heads, dim)
    k = torch.randn(total, heads, dim)
    v = torch.randn(total, heads, dim)

    ref_parts = []
    for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
        out_i = F.scaled_dot_product_attention(
            q[start:end].permute(1, 0, 2).unsqueeze(0),
            k[start:end].permute(1, 0, 2).unsqueeze(0),
            v[start:end].permute(1, 0, 2).unsqueeze(0),
        )
        ref_parts.append(out_i.squeeze(0).permute(1, 0, 2))
    ref = torch.cat(ref_parts, dim=0)

    ctx = {"shape_key": (1, 16, 16, 5), "active_backend": "sdpa"}
    attn = BucketedVarlenAttention(nn.Identity(), window_method="win", backend="sdpa", plan_cache={}, context=ctx)
    out1 = attn(q, k, v, cu, cu)
    torch.testing.assert_close(out1, ref, atol=1e-5, rtol=1e-5)

    # Second call with same shape_key must reuse plan without calling cu.tolist().
    cu_fresh = torch.tensor([0, 5, 13, 18, 29, 37], dtype=torch.int32)
    out2 = attn(q, k, v, cu_fresh, cu_fresh)
    torch.testing.assert_close(out2, ref, atol=1e-5, rtol=1e-5)
    assert len(attn.plan_cache) == 1 and ("win", (1, 16, 16, 5)) in attn.plan_cache

    # Uniform length fast-path (is_identity=True)
    cu_uni = torch.tensor([0, 6, 12, 18], dtype=torch.int32)
    q_u, k_u, v_u = torch.randn(18, heads, dim), torch.randn(18, heads, dim), torch.randn(18, heads, dim)
    ctx["shape_key"] = (1, 8, 8, 5)
    out_u = attn(q_u, k_u, v_u, cu_uni, cu_uni)
    assert attn.plan_cache[("win", (1, 8, 8, 5))].is_identity
    assert out_u.shape == q_u.shape


def test_keep_bf16_patterns_skips_txt_branch():
    model = nn.Module()
    b0 = nn.Module()
    b0.attn = nn.Module()
    b0.attn.proj_qkv = nn.Module()
    b0.attn.proj_qkv.vid = nn.Linear(256, 256, bias=False)
    b0.attn.proj_qkv.txt = nn.Linear(256, 256, bias=False)
    model.blocks = nn.ModuleList([b0])
    cfg = SeedVR2Config(
        quant_mode="int8_convrot",
        keep_bf16_patterns=("blocks.35", "*.txt", "*.txt.*"),
        compute_dtype=torch.float32,
    )
    prepare_dit(model, cfg)
    assert isinstance(model.blocks[0].attn.proj_qkv.vid, Int8ConvRotLinear)
    assert isinstance(model.blocks[0].attn.proj_qkv.txt, nn.Linear)
    assert model.blocks[0].attn.proj_qkv.txt.weight.dtype == torch.float32


def test_explicit_upstream_path(tmp_path, monkeypatch):
    monkeypatch.setenv("SEEDVR2_UPSTREAM_DIR", str(tmp_path))
    reference = tmp_path / "reference"
    (reference / "configs_7b").mkdir(parents=True)
    (reference / "configs_7b/main.yaml").touch()
    monkeypatch.setattr(upstream, "REFERENCE", reference)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    assert upstream.resolve_upstream() == reference
    (tmp_path / "configs_7b").mkdir()
    (tmp_path / "configs_7b/main.yaml").touch()
    assert upstream.resolve_upstream() == tmp_path and sys.path[0] == str(tmp_path)


def test_clone_uses_pinned_commit_when_origin_advances(tmp_path, monkeypatch):
    origin = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", str(origin)], check=True)
    config = origin / "configs_7b/main.yaml"
    config.parent.mkdir()
    git = ["git", "-C", str(origin), "-c", "user.name=Test", "-c", "user.email=test@localhost",
           "-c", "commit.gpgsign=false"]
    config.write_text("pinned")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "Pinned"], check=True)
    pin = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    config.write_text("later")
    subprocess.run([*git, "commit", "-qam", "Later"], check=True)
    monkeypatch.delenv("SEEDVR2_UPSTREAM_DIR", raising=False)
    monkeypatch.setattr(upstream, "REFERENCE", tmp_path / "missing")
    monkeypatch.setattr(upstream, "REMOTE", tmp_path / "local")
    monkeypatch.setattr(upstream, "REVISION", pin)
    monkeypatch.setattr(upstream, "REPO", origin.as_uri())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    tree = upstream.resolve_upstream()
    assert (tree / "configs_7b/main.yaml").read_text() == "pinned"
    assert subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip() == pin


def test_pinned_upstream_safetensors_round_trip(tmp_path, monkeypatch):
    """Use the real constructors, checkpoint hooks, window attention and VAE at tiny widths."""
    root = upstream.REFERENCE
    if not (root / "configs_7b/main.yaml").is_file():
        pytest.skip("Pinned upstream reference is unavailable")
    for dependency in ("diffusers", "rotary_embedding_torch", "omegaconf", "safetensors"):
        pytest.importorskip(dependency)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(root))
    from omegaconf import OmegaConf
    from safetensors.torch import save_file
    from src.common.config import create_object, load_config

    cfg = load_config(str(root / "configs_7b/main.yaml"))
    with torch.device("meta"):
        keys = create_object(cfg.dit.model).state_dict().keys()
    assert len(keys) == 1128 and sum(k.startswith("blocks.35.") for k in keys) == 31
    cfg.dit.model.update(dict(vid_dim=64, num_layers=2, heads=1, head_dim=64))
    vae_yaml = Path("src/models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml")
    vae_cfg = load_config(str(root / vae_yaml))
    vae_cfg.update(dict(block_out_channels=[32] * 4, layers_per_block=1))
    (tmp_path / vae_yaml).parent.mkdir(parents=True)
    OmegaConf.save(vae_cfg, tmp_path / vae_yaml)
    (tmp_path / "configs_7b").mkdir()
    OmegaConf.save(cfg, tmp_path / "configs_7b/main.yaml")
    dit_state = create_object(cfg.dit.model).state_dict()
    save_file({k: v.to(torch.float8_e4m3fn) for k, v in dit_state.items()}, tmp_path / "dit.safetensors")
    vae_state = create_object(OmegaConf.merge(cfg.vae.model, vae_cfg)).state_dict()
    save_file(vae_state, tmp_path / "vae.safetensors")
    a_key = "blocks.0.attn.proj_qkv.vid"
    save_file({a_key + ".lora_A.weight": torch.randn(32, 64).bfloat16() * .01,
               a_key + ".lora_B.weight": torch.randn(192, 32).bfloat16() * .01}, tmp_path / "lora.safetensors")

    monkeypatch.setenv("SEEDVR2_UPSTREAM_DIR", str(tmp_path))
    config = SeedVR2Config(group_size=16, vae_dtype=torch.float32, lora_path=tmp_path / "lora.safetensors")
    dit = SeedVR2DiT.from_checkpoint(tmp_path / "dit.safetensors", config, embedding_path=root / "pos_emb.pt")
    vae = SeedVR2VAE.from_checkpoint(tmp_path / "vae.safetensors", config)
    z = vae.encode(torch.ones(1, 3, 64, 64))
    assert z.shape == (1, 16, 8, 8)
    image = vae.decode(dit.denoise(z, torch.randn_like(z)))
    assert image.shape == (1, 3, 64, 64) and image.isfinite().all()

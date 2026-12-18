"""Release weight shapes, joint attention semantics and prefix-cache parity."""

import pytest

torch = pytest.importorskip("torch")

from qwen21_infer import QwenImage21DiT, QwenImage21KVCache
from qwen21_infer.ops.attention import (
    block_causal_sdpa_prefill, build_flex_block_causal_mask, dense_attention,
    flex_block_causal_prefill, prefix_segments,
)
from qwen21_infer.runtime.compile import compile_dit


def inputs(ncond, batch=1):
    # The two condition slots touch. Two right-padded text positions follow them.
    slots = [False] + [True] * ncond + [False] * 3
    valid = [True] * (len(slots) - 2) + [False, False]
    return dict(hidden_states=torch.randn(batch, 4 * (1 + ncond), 4),
                encoder_hidden_states=torch.randn(batch, len(slots), 12),
                timestep=torch.linspace(0.4, 0.8, batch),
                img_shapes=[[(1, 2, 2)] * (ncond + 1)] * batch,
                img_mask=torch.tensor([slots + [True]] * batch),
                encoder_hidden_states_mask=torch.tensor([valid] * batch))


@pytest.mark.parametrize("ncond", [0, 1, 2], ids=["t2i", "edit", "adjacent_images"])
@torch.no_grad()
def test_cached_and_full_forward(dit, ncond):
    data = inputs(ncond, batch=2)
    cache = QwenImage21KVCache(3)
    prefill = dit(**data, kv_cache=cache, kv_cache_mode="extract")
    assert prefill.shape == (2, 4 + 4 * (1 + ncond), 4)
    torch.testing.assert_close(prefill, dit(**data), rtol=0, atol=0)
    data["timestep"] *= 0.5
    data["hidden_states"][:, -4:] = torch.randn(2, 4, 4)
    decoded = dit(**data, kv_cache=cache, kv_cache_mode="cached")
    assert decoded.shape == (2, 4, 4)
    assert (decoded - dit(**data)[:, -4:]).abs().max().item() < 1e-5


@torch.no_grad()
def test_causal_isolation_and_cache_storage(dit):
    data = inputs(2)

    def extract():
        cache = QwenImage21KVCache(3)
        dit(**data, kv_cache=cache, kv_cache_mode="extract")
        return [layer.get() for layer in cache.layer_caches]

    original = extract()
    data["hidden_states"][:, -4:] += 100
    for old, new in zip(original, extract()):
        for a, b in zip(old, new):
            assert torch.equal(a, b)
            assert a.untyped_storage().nbytes() == a.numel() * a.element_size()

    data["hidden_states"][:, 4:8] *= -7
    for old, new in zip(original, extract()):
        for a, b in zip(old, new):
            # One text token and the entire first image precede the second image.
            assert torch.equal(a[:, :5], b[:, :5])


@torch.no_grad()
def test_padded_text_is_never_a_key(dit):
    data = inputs(2)
    original = dit(**data)[:, -4:]
    data["encoder_hidden_states"][:, -2:] += torch.randn(1, 2, 12) * 100
    cache = QwenImage21KVCache(3)
    prefill = dit(**data, kv_cache=cache, kv_cache_mode="extract")[:, -4:]
    decoded = dit(**data, kv_cache=cache, kv_cache_mode="cached")
    for actual in (prefill, decoded):
        assert (actual - original).abs().max().item() < 1e-5


@pytest.mark.parametrize("flex", [False, True])
def test_attention_against_full_mask(flex):
    ids = torch.tensor([-1, -1, 0, 0, 1, 1, -1, -1, 2, 2, 2])
    valid = torch.ones(2, len(ids), dtype=torch.bool)
    valid[1, 7] = False
    q, k, v = torch.randn(3, 2, len(ids), 2, 8)
    same = (ids[:, None] == ids) & (ids >= 0)
    allowed = same | torch.ones_like(same).tril()
    expected = dense_attention(q, k, v, attn_mask=allowed & valid[:, None, None, :])
    if flex:
        pytest.importorskip("torch.nn.attention.flex_attention")
        mask = build_flex_block_causal_mask(ids, valid, 2, q.device)
        result = flex_block_causal_prefill(q, k, v, mask)
    else:
        segments = prefix_segments(ids, 8)
        assert segments == [(0, 2, True), (2, 4, False), (4, 6, False), (6, 8, True)]
        result = block_causal_sdpa_prefill(q, k, v, segments, valid)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-5)


@torch.no_grad()
def test_regional_compile(dit):
    data = inputs(1)
    expected = dit(**data)
    compiled = compile_dit(dit, "regional", backend="eager", fullgraph=True)
    cache = QwenImage21KVCache(3)
    actual = compiled(**data, kv_cache=cache, kv_cache_mode="extract")
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(compiled(**data, kv_cache=cache, kv_cache_mode="cached"), expected[:, -4:])


def test_release_weight_shapes():
    # From both transformer shard headers of Qwen/Qwen-Image-2.1-Turbo.
    expected = {
        "img_in.weight": (4096, 64), "modulation.1.weight": (16384, 4096),
        "norm_out.linear.weight": (4096, 4096), "proj_out.weight": (64, 4096),
        "time_text_embed.timestep_embedder.linear_1.weight": (4096, 256),
        "time_text_embed.timestep_embedder.linear_2.weight": (4096, 4096),
        "txt_in.in_layer.weight": (4096, 4096), "txt_in.out_layer.weight": (4096, 4096),
        "txt_in.text_norm.weight": (4096,),
    }
    block = {"attn.norm_q": (128,), "attn.norm_k": (128,), "attn.to_q": (4096, 4096),
             "attn.to_k": (4096, 4096), "attn.to_v": (4096, 4096), "attn.to_out.0": (4096, 4096),
             "img_mlp.gate_layer": (12288, 4096), "img_mlp.proj": (12288, 4096), "img_mlp.out": (4096, 12288)}
    expected.update({f"transformer_blocks.{i}.{key}.weight": shape for i in range(32) for key, shape in block.items()})
    with torch.device("meta"):
        state = QwenImage21DiT().state_dict()
    assert len(state) == 297
    assert {k: tuple(v.shape) for k, v in state.items()} == expected


def test_convrot_release_weight_shapes():
    projections = {"attn.to_q": (4096, 4096), "attn.to_k": (4096, 4096), "attn.to_v": (4096, 4096),
                   "attn.to_out.0": (4096, 4096), "img_mlp.gate_up": (24576, 4096), "img_mlp.out": (4096, 12288)}
    shapes = {f"transformer_blocks.{i}.{name}": shape
              for i in range(32) for name, shape in projections.items()}
    meta = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    with torch.device("meta"):
        state = QwenImage21DiT(quant_map=dict.fromkeys(shapes, meta)).state_dict()
    assert len(state) == 9 + 32 * (2 + 2 * len(projections))
    for name, (out_features, in_features) in shapes.items():
        assert state[f"{name}.weight"].shape == (out_features, in_features)
        assert state[f"{name}.weight"].dtype == torch.int8
        assert state[f"{name}.weight_scale"].shape == (out_features, 1)
        assert state[f"{name}.weight_scale"].dtype == torch.float32
    for i in range(32):
        for name in ("norm_q", "norm_k"):
            assert state[f"transformer_blocks.{i}.attn.{name}.weight"].shape == (128,)


@torch.no_grad()
def test_diffusers_reference_values(dit):
    # Sampled from the joint fp32 output of Diffusers 0.42.1 with these fixture weights.
    torch.manual_seed(322)
    actual = dit(**inputs(2)).flatten()[::8]
    expected = torch.tensor([0.37980309, -0.32848671, 0.55008698, -1.10036016,
                             -0.34271300, 0.20792955, -0.04221755, -0.30278233])
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

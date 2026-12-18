"""Gradient and adapter contracts for dense and ConvRot DiT projections."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")
from torch import nn
from torch.nn import functional as F

from h3_infer.ops.quant import Int8ConvRotLinear as H3Int8ConvRotLinear
from qwen21_infer import QwenImage21DiT, QwenImage21KVCache, QwenImage21TurboPipeline
from shared_ops import LoRALinear, inject_lora, load_lora, lora_parameters, lora_state_dict, save_lora
from shared_ops.convrot import Int8ConvRotLinear, quantize_int8_rowwise, rotate_activation, rotate_weight


@pytest.mark.parametrize("linear_type", [Int8ConvRotLinear, H3Int8ConvRotLinear])
@pytest.mark.parametrize("convrot", [False, True])
def test_convrot_backward_is_dequantized_input_gradient(linear_type, convrot):
    torch.manual_seed(8)
    linear = linear_type(8, 5, convrot=convrot, convrot_groupsize=4, bias=True)
    linear.weight.random_(-127, 128)
    # Exercise the scale-vector layout accepted by the operator as well as column scales.
    if convrot:
        linear.weight_scale = nn.Parameter(linear.weight_scale.flatten(), requires_grad=False)
    linear.weight_scale.uniform_(0.001, 0.1)
    linear.bias.normal_()
    x = torch.randn(2, 3, 8, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    w_deq = linear.weight.float() * linear.weight_scale.reshape(-1, 1)
    reference = F.linear(rotate_activation(ref_x, 4) if convrot else ref_x, w_deq, linear.bias)
    upstream = torch.randn_like(reference)
    linear(x).backward(upstream)
    reference.backward(upstream)
    assert torch.allclose(x.grad, ref_x.grad)
    assert all(p.grad is None and not p.requires_grad for p in linear.parameters())

    empty = torch.empty(2, 0, 8, requires_grad=True)
    linear(empty).sum().backward()
    assert empty.grad.shape == empty.shape


@pytest.mark.parametrize("quantized", [False, True])
def test_lora_round_trip(tmp_path, quantized):
    torch.manual_seed(11)
    base = nn.Linear(8, 5)
    if quantized:
        base = Int8ConvRotLinear(8, 5, convrot_groupsize=4)
        base.weight.random_(-127, 128)
        base.weight_scale.uniform_(0.001, 0.1)
    model = nn.ModuleDict({"attn": nn.ModuleDict({"to_out": nn.Sequential(base)}), "not_to_q": nn.Linear(8, 5)})
    reloaded = deepcopy(model)
    x = torch.randn(2, 3, 8)
    expected_base = base(x)
    assert inject_lora(model, rank=2, alpha=3.5, dropout=0.1, scale=-0.75) == ["attn.to_out.0"]
    adapter = model.attn.to_out[0]
    assert isinstance(adapter, LoRALinear)
    assert torch.equal(adapter(x), expected_base)
    assert lora_parameters(model) == [adapter.lora_A.weight, adapter.lora_B.weight]
    assert {p for p in model.parameters() if p.requires_grad} == set(lora_parameters(model))
    assert inject_lora(model) == []
    assert all(p.requires_grad for p in lora_parameters(model))

    with torch.no_grad():
        adapter.lora_B.weight.normal_()
    model.eval()
    path = tmp_path / "adapter.safetensors"
    state = lora_state_dict(model)
    assert set(state) == {f"diffusion_model.attn.to_out.0.{key}" for key in ("lora_A.weight", "lora_B.weight", "alpha")}
    save_lora(model, path, prefix="transformer.", metadata={"test": "true"})
    assert load_lora(reloaded, path, scale=-0.75, merge=not quantized) == ["attn.to_out.0"]
    projection = reloaded.attn.to_out[0]
    assert isinstance(projection, LoRALinear if quantized else nn.Linear)
    if quantized:
        assert all(not p.requires_grad for p in projection.parameters())
    torch.testing.assert_close(projection(x), adapter(x))

    resumed = deepcopy(model)
    with torch.no_grad():
        resumed.attn.to_out[0].lora_B.weight.zero_()
    load_lora(resumed, path, scale=-0.75)
    torch.testing.assert_close(resumed.attn.to_out[0](x), adapter(x))
    assert all(p.requires_grad for p in lora_parameters(resumed))


@pytest.fixture
def fused_dit(dit):
    projections = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.gate_up", "img_mlp.out")
    meta = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
    quant_map = {f"transformer_blocks.{i}.{projection}": meta for i in range(dit.config.num_layers)
                 for projection in projections}
    model = QwenImage21DiT(dit.config, attention_backend="sdpa", quant_map=quant_map)
    state = dit.state_dict()
    for i in range(dit.config.num_layers):
        prefix = f"transformer_blocks.{i}.img_mlp"
        state[f"{prefix}.gate_up.weight"] = torch.cat([state.pop(f"{prefix}.{name}.weight")
                                                     for name in ("gate_layer", "proj")])
    for name in quant_map:
        key = f"{name}.weight"
        state[key], state[f"{name}.weight_scale"] = quantize_int8_rowwise(rotate_weight(state[key], 4))
    model.load_state_dict(state)
    return model, quant_map


def _sample(nref):
    sample = {"latent": torch.randn(1, 4, 1, 2, 4), "prompt_embeds": torch.randn(1, 5, 12),
              "prompt_embeds_mask": torch.tensor([1, 1, 1, 1, 0])}
    if nref == 1:
        sample.update(condition_latents=[torch.randn(4, 4)], condition_shapes=[(1, 2, 2)],
                      image_pad_mask=torch.tensor([False, True, False, False, False]))
    if nref == 2:
        sample.update(latent=sample["latent"].flatten(2).transpose(1, 2),
                      condition_latents=[torch.randn(1, 4, 1, 2, 2), torch.randn(1, 8, 4)],
                      img_shapes=[[(1, 2, 2), (1, 4, 2), (1, 2, 4)]])
    return sample


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from recipes import qwen21_lora_train

    return qwen21_lora_train


@pytest.mark.parametrize("nref", [0, 1, 2], ids=["t2i", "single-reference", "multi-reference"])
def test_checkpointed_int8_lora_training(fused_dit, recipe, nref):
    dit, _ = fused_dit
    dit.train()
    dit.enable_gradient_checkpointing(True)
    assert any(name.endswith("gate_up") for name in inject_lora(dit, rank=2, dropout=0.1))
    adapters = [module for module in dit.modules() if isinstance(module, LoRALinear)]
    assert all(isinstance(module.base_layer, Int8ConvRotLinear) for module in adapters)
    params = lora_parameters(dit)
    optimizer = torch.optim.AdamW(params, lr=0.01)
    sample = _sample(nref)
    timestep = torch.tensor([0.5])
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = recipe._flow_matching_loss(dit, sample, timestep, "cpu", torch.float32)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        optimizer.step()
    assert adapters[0].lora_A.weight.grad.abs().sum() > 0
    assert adapters[0].lora_B.weight.grad.abs().sum() > 0
    base_params = set(dit.parameters()) - set(params)
    assert all(p.grad is None and not p.requires_grad for p in base_params)
    with pytest.raises(ValueError, match="gradient_checkpointing is incompatible with kv_cache"):
        dit(None, None, None, None, None, kv_cache=QwenImage21KVCache(dit.config.num_layers))


def test_train_recipe_checkpoint_and_pipeline_inference(tmp_path, fused_dit, vae, recipe):
    dit, quant_map = fused_dit
    cache = tmp_path / "cache"
    cache.mkdir()
    torch.save(_sample(2), cache / "edit.pt")
    for name, module in (("transformer", dit), ("vae", vae)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(asdict(module.config)))
    safetensors.save_file(vae.state_dict(), tmp_path / "vae" / "diffusion_pytorch_model.safetensors")
    (tmp_path / "model_index.json").write_text('{"sample_sigmas": [1.0, 0.5]}')
    checkpoint = tmp_path / "convrot.safetensors"
    state = dit.state_dict()
    for name, meta in quant_map.items():
        state[f"{name}.comfy_quant"] = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)
    safetensors.save_file(state, checkpoint)

    output = tmp_path / "output"
    assert recipe.main(["--cache-dir", str(cache), "--output-dir", str(output), "--model-dir", str(tmp_path),
                        "--dit-checkpoint", str(checkpoint), "--rank", "2", "--steps", "1", "--grad-accum", "2"]) == 0
    adapter, = output.iterdir()
    assert adapter.name == "lora-000001.safetensors"
    pipe = QwenImage21TurboPipeline.from_pretrained(tmp_path, device="cpu", dtype=torch.float32,
                                                   quantization="int8_convrot", dit_checkpoint=checkpoint,
                                                   lora_path=adapter, lora_scale=0.5)
    projection = pipe.dit.transformer_blocks[0].img_mlp.gate_up
    assert isinstance(projection, LoRALinear) and projection.scale == 0.5 and not projection.training
    assert projection.lora_B.weight.abs().sum() > 0
    latent = pipe(prompt_embeds=torch.randn(1, 5, 12), height=8, width=8, seed=7, output_type="latent")
    assert latent.shape == (1, 4, 4) and torch.isfinite(latent).all()


def test_bf16_training_resume_and_pipeline_merge(tmp_path, dit, vae, recipe):
    cache = tmp_path / "cache"
    cache.mkdir()
    sample = _sample(0)
    sample["latent"] = sample["latent"].flatten(2).squeeze(0).T
    torch.save(sample, cache / "text.pt")
    for name, module in (("transformer", dit), ("vae", vae)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(asdict(module.config)))
        safetensors.save_file(module.state_dict(), directory / "diffusion_pytorch_model.safetensors")
    (tmp_path / "model_index.json").write_text('{"sample_sigmas": [1.0, 0.5]}')

    output = tmp_path / "output"
    args = ["--cache-dir", str(cache), "--output-dir", str(output), "--model-dir", str(tmp_path),
            "--dit-quant", "bf16", "--rank", "2", "--steps", "1", "--timestep-sampling", "logit_normal"]
    with torch.inference_mode():
        assert recipe.main(args) == 0
    path = output / "lora-000001.safetensors"
    key = "diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight"
    previous_b = safetensors.load_file(path)[key].clone()
    assert recipe.main([*args, "--resume-lora", str(path)]) == 0
    assert not torch.equal(safetensors.load_file(path)[key], previous_b)

    pipe = QwenImage21TurboPipeline.from_pretrained(tmp_path, device="cpu", dtype=torch.float32,
                                                   lora_path=path, lora_scale=0.5)
    merged = pipe.dit.transformer_blocks[0].attn.to_q
    assert isinstance(merged, nn.Linear)
    load_lora(dit, path, scale=0.5)
    original = dit.transformer_blocks[0].attn.to_q
    x = torch.randn(2, 3, merged.in_features)
    torch.testing.assert_close(merged(x), original(x))

"""Turbo schedule, strict checkpoint loading and end-to-end CFG=1 inference."""

import json
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import numpy as np
from PIL import Image
from safetensors.torch import save_file

from qwen21_infer import QwenImage21DiT, QwenImage21TurboPipeline, QwenImage21TurboScheduleConfig, QwenImage21TurboScheduler
from qwen21_infer.ops.quant import Int8ConvRotLinear, quantize_int8_rowwise, rotate_weight
from qwen21_infer.pipeline import calculate_dimensions
from qwen21_infer.runtime.loader import inspect_comfy_quant_map, load_safetensors


def test_turbo_schedule(tmp_path):
    grid = (1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568)
    index = tmp_path / "model_index.json"
    index.write_text(json.dumps({"sample_sigmas": grid}))
    config = QwenImage21TurboScheduleConfig.from_model_index(index)
    assert config.sample_sigmas == QwenImage21TurboScheduleConfig().sample_sigmas == grid
    scheduler = QwenImage21TurboScheduler(config)
    torch.testing.assert_close(scheduler.sigmas, torch.tensor((*grid, 0)), atol=0, rtol=0)
    assert scheduler.num_inference_steps == 8
    latents = torch.tensor([1.2, -0.3], dtype=torch.bfloat16)
    velocity = torch.tensor([0.07, 0.23], dtype=torch.bfloat16)
    for i, delta in enumerate(scheduler.sigmas.diff()):
        result = scheduler.step(velocity, i, latents)
        assert result.dtype == latents.dtype
        assert torch.equal(result, (latents.float() + velocity.float() * delta).bfloat16())
        latents = result


@pytest.mark.parametrize("sharded", [False, True])
def test_loader_meta(tmp_path, sharded):
    src = torch.nn.Linear(7, 3)
    state = src.state_dict()
    path = tmp_path / "weights.safetensors"
    if sharded:
        path = tmp_path / "weights.safetensors.index.json"
        names = {key: key + ".safetensors" for key in state}
        for key, filename in names.items():
            save_file({key: state[key]}, tmp_path / filename)
        path.write_text(json.dumps({"weight_map": names}))
    else:
        save_file(state, path)
    with torch.device("meta"):
        target = torch.nn.Linear(7, 3)
    load_safetensors(target, path, dtype_override=torch.float64)
    for name, tensor in target.state_dict().items():
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float64
        assert torch.equal(tensor, state[name].double())


@pytest.mark.parametrize("problem", ["missing", "unexpected", "shape"])
def test_loader_validates_all_headers_first(tmp_path, problem):
    module = torch.nn.Linear(7, 3)
    before = module.weight.detach().clone()
    save_file({"weight": before + 5}, tmp_path / "1.safetensors")
    payload = {"bias": torch.ones(4 if problem == "shape" else 3)}
    if problem == "missing":
        payload.clear()
    if problem == "unexpected":
        payload["other"] = torch.ones(1)
    save_file(payload, tmp_path / "2.safetensors")
    path = tmp_path / "weights.safetensors.index.json"
    path.write_text(json.dumps({"weight_map": {"weight": "1.safetensors", "bias": "2.safetensors"}}))
    with pytest.raises(ValueError, match=problem):
        load_safetensors(module, path)
    assert torch.equal(module.weight, before)


@pytest.mark.parametrize(("tensor", "message"), [
    (torch.tensor([0], dtype=torch.int8), "uint8"),
    (torch.tensor([255], dtype=torch.uint8), "UTF-8"),
    (torch.tensor(list(b"{"), dtype=torch.uint8), "JSON"),
    (torch.tensor(list(b"[]"), dtype=torch.uint8), "JSON object"),
])
def test_invalid_comfy_quant_metadata(tmp_path, tensor, message):
    path = tmp_path / "comfy.safetensors"
    save_file({"proj.comfy_quant": tensor}, path)
    with pytest.raises(ValueError, match=message):
        inspect_comfy_quant_map(path)


@pytest.mark.parametrize(("key", "dtype", "expected"), [
    ("weight", torch.uint8, "I8"), ("weight_scale", torch.float16, "F32"),
])
def test_loader_rejects_invalid_fixed_dtypes(tmp_path, key, dtype, expected):
    layer = Int8ConvRotLinear(4, 2)
    payload = dict(weight=torch.ones(2, 4, dtype=torch.int8), weight_scale=torch.ones(2, 1))
    payload[key] = payload[key].to(dtype)
    path = tmp_path / "comfy.safetensors"
    save_file(payload, path)
    with pytest.raises(ValueError, match=rf"{key} has dtype .* expected {expected}"):
        load_safetensors(layer, path, dtype_override=torch.float16)


@pytest.mark.parametrize("edit", [False, True], ids=["t2i", "multi_image_edit"])
@torch.no_grad()
def test_eight_step_pipeline(dit, vae, edit):
    pipe = QwenImage21TurboPipeline(dit, vae, device="cpu", staged_vram=edit)
    images, slots = [], [False] * 4
    if edit:
        images = [Image.new("RGBA", (60, 32), (50, 12, 190, 70)), Image.new("RGB", (30, 45), "teal")]
        counts = []
        for image in images:
            width, height = calculate_dimensions(32**2, image.width / image.height)
            counts.append(width * height // (4 * 4**2))
        slots = [False] + [True] * sum(counts) + [False] * 3
    embeds = torch.randn(1, len(slots), 12)
    args = dict(prompt_embeds=embeds, image_pad_mask=torch.tensor([slots]), condition_images=images,
                height=32, width=32, output_resolution=32, seed=7)
    calls = []
    latent, stats = pipe(**args, output_type="latent", return_stats=True,
                         step_callback=lambda i, z, v: calls.append((i, z.shape, v.shape)))
    assert latent.shape == (1, 64, 4)
    assert calls == [(i, latent.shape, latent.shape) for i in range(8)]
    assert len(stats.step_ms) == 8 and stats.prefill_ms == stats.step_ms[0] > 0 and stats.peak_vram_bytes is None
    no_cache = pipe(**args, use_kv_cache=False, output_type="latent")
    assert (latent - no_cache).abs().max().item() < 1e-5
    out = pipe(**args)
    assert isinstance(out, Image.Image) and out.mode == "RGBA" and out.size == (32, 32)
    pixels = pipe(**args, output_type="pt")
    array = pipe(**args, output_type="np")
    np.testing.assert_array_equal(array, pixels.permute(0, 2, 3, 1).numpy())
    np.testing.assert_array_equal(np.asarray(out), (array[0] * 255).round().astype(np.uint8))


def test_from_pretrained(tmp_path, dit, vae):
    for name, module in [("transformer", dit), ("vae", vae)]:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(asdict(module.config)))
        save_file(module.state_dict(), directory / "diffusion_pytorch_model.safetensors")
    (tmp_path / "model_index.json").write_text('{"sample_sigmas": [1.0, 0.5]}')
    pipe = QwenImage21TurboPipeline.from_pretrained(tmp_path, device="cpu", dtype=torch.float32)
    assert pipe.scheduler.num_inference_steps == 2
    args = dict(prompt_embeds=torch.randn(1, 5, 12), height=32, width=32, seed=11, output_type="pt")
    result = pipe(**args)
    eager = QwenImage21TurboPipeline(dit, vae)
    torch.testing.assert_close(result, eager(**args, sigmas=(1.0, 0.5)), atol=0, rtol=0)


@pytest.mark.parametrize("quantization", ["int8", "int8_convrot"])
def test_from_pretrained_quantizes_bf16(tmp_path, dit, vae, quantization):
    dit = QwenImage21DiT(replace(dit.config, num_layers=1, num_attention_heads=32)).bfloat16()
    for name, model in (("transformer", dit), ("vae", vae)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(asdict(model.config)))
        save_file(model.state_dict(), directory / "diffusion_pytorch_model.safetensors")
    (tmp_path / "model_index.json").write_text('{"sample_sigmas": [1.0, 0.5]}')
    pipe = QwenImage21TurboPipeline.from_pretrained(
        tmp_path, device="cpu", dtype=torch.bfloat16, quantization=quantization,
    )
    convrot = quantization == "int8_convrot"
    layer = pipe.dit.transformer_blocks[0].attn.to_q
    assert isinstance(layer, Int8ConvRotLinear) and layer.convrot is convrot
    weight = dit.transformer_blocks[0].attn.to_q.weight.detach()
    expected_weight, expected_scale = quantize_int8_rowwise(rotate_weight(weight) if convrot else weight)
    torch.testing.assert_close(layer.weight, expected_weight)
    torch.testing.assert_close(layer.weight_scale, expected_scale)


def test_from_pretrained_comfy_convrot(tmp_path, dit, vae):
    dit.bfloat16()
    for name, model in (("transformer", dit), ("vae", vae)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(asdict(model.config)))
    save_file(vae.state_dict(), tmp_path / "vae" / "diffusion_pytorch_model.safetensors")
    (tmp_path / "model_index.json").write_text('{"sample_sigmas": [1.0, 0.5]}')

    checkpoint = tmp_path / "qwen_image_2.1_turbo_int8_convrot.safetensors"
    state = dit.state_dict()
    meta = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
    encoded = torch.tensor(list(json.dumps(meta).encode()), dtype=torch.uint8)
    quant_map = {}
    for i in range(len(dit.transformer_blocks)):
        prefix = f"transformer_blocks.{i}"
        gate, up = (state.pop(f"{prefix}.img_mlp.{name}.weight") for name in ("gate_layer", "proj"))
        state[f"{prefix}.img_mlp.gate_up.weight"] = torch.cat((gate, up))
        for projection in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.gate_up", "img_mlp.out"):
            name = f"{prefix}.{projection}"
            key = f"{name}.weight"
            state[key], state[f"{name}.weight_scale"] = quantize_int8_rowwise(rotate_weight(state[key], 16))
            state[f"{name}.comfy_quant"] = encoded.clone()
            quant_map[name] = meta
        if i:
            state[f"{prefix}.attn.comfy_attention.config"] = torch.zeros(2, dtype=torch.uint8)
    save_file(state, checkpoint)
    assert inspect_comfy_quant_map(checkpoint) == quant_map

    pipe = QwenImage21TurboPipeline.from_pretrained(
        tmp_path, device="cpu", dtype=torch.bfloat16, quantization="int8_convrot", dit_checkpoint=checkpoint,
    )
    assert pipe.dit.img_in.weight.dtype == torch.bfloat16
    mlp = pipe.dit.transformer_blocks[0].img_mlp
    assert not hasattr(mlp, "gate_layer") and not hasattr(mlp, "proj")
    assert isinstance(mlp.gate_up, Int8ConvRotLinear) and mlp.gate_up.convrot_groupsize == 16
    assert mlp.gate_up.weight_scale.dtype == torch.float32
    torch.testing.assert_close(mlp.gate_up.weight_scale, state["transformer_blocks.0.img_mlp.gate_up.weight_scale"])
    x = torch.randn(5, 16, dtype=torch.bfloat16)
    reference = dit.transformer_blocks[0].img_mlp(x)
    torch.testing.assert_close(mlp(x), reference, atol=0.02, rtol=0)
    result = pipe(prompt_embeds=torch.randn(1, 5, 12), height=32, width=32, seed=7, output_type="latent")
    assert result.shape == (1, 64, 4) and result.isfinite().all()


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("placement", [{}, {"device_map": "auto"},
                                       {"device_map": "auto", "max_memory": {0: "12GiB", "cpu": "24GiB"}}])
def test_prompt_encoder_contract(tmp_path, monkeypatch, edit, placement):
    from qwen21_infer.runtime.text_encoder import Qwen3VLPromptEncoder

    class Processor:
        @classmethod
        def from_pretrained(cls, path):
            assert path == tmp_path / "processor"
            return cls()

        tokenizer = SimpleNamespace(encode=lambda token: [42])

        def apply_chat_template(self, messages, tokenize, return_dict):
            assert messages[0]["content"][0]["text"] == "Comprehend and analyze the provided prompt."
            return [[11, 12]]

        def __call__(self, **kwargs):
            system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
            vision = ""
            if edit:
                vision = ("<image1><|vision_start|><|image_pad|><|vision_end|> "
                          "<image2><|vision_start|><|image_pad|><|vision_end|>")
                images = kwargs.pop("images")
                assert len(images) == 4
                assert [im.getpixel((0, 0)) for im in images] == [(255, 255, 255), (0, 0, 0)] * 2
            assert kwargs == dict(text=[system + "<|im_start|>user\n" + vision + p
                                        + "<|im_end|>\n<|im_start|>assistant\n" for p in (" ", "draw")],
                                  padding=True, padding_side="left", return_tensors="pt")
            ids = torch.tensor([[0, 11, 12, 42, 13], [11, 12, 3, 42, 14]])
            inputs = SimpleNamespace(input_ids=ids, attention_mask=ids.ne(0), mm_token_type_ids=ids.eq(42))
            if edit:
                inputs.pixel_values = torch.ones(1)
                inputs.image_grid_thw = torch.ones(1, 3)
            def move(device):
                assert device == torch.device("cuda:1" if placement else "cpu")
                return inputs

            inputs.to = move
            return inputs

    class Encoder(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, path, torch_dtype, **kwargs):
            assert path == tmp_path / "text_encoder"
            assert kwargs == placement
            return cls()

        def to(self, device):
            assert not placement
            return super().to(device)

        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.norm = torch.nn.LayerNorm(1)

        def forward(self, input_ids, attention_mask, mm_token_type_ids, output_hidden_states, **kwargs):
            assert output_hidden_states and bool(kwargs) == edit
            return SimpleNamespace(hidden_states=[self.model.language_model.norm(input_ids.float().unsqueeze(-1))])

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen3VLProcessor=Processor, Qwen3VLForConditionalGeneration=Encoder))
    if placement:
        Encoder.get_input_embeddings = lambda self: SimpleNamespace(weight=SimpleNamespace(device=torch.device("cuda:1")))
    encoder = Qwen3VLPromptEncoder(tmp_path, **placement)
    transparent = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    images = [transparent, Image.new("RGB", (4, 4))] if edit else None
    embeds, valid, slots = encoder(["", "draw"], images)
    assert embeds.squeeze(-1).tolist() == [[42, 13, 0], [3, 42, 14]]
    assert valid.tolist() == [[1, 1, 0], [1, 1, 1]]
    assert slots.tolist() == [[True, False, False], [False, True, False]]
    assert transparent.getpixel((0, 0)) == (255, 0, 0, 0)
    assert not encoder.text_encoder.model.language_model.norm._forward_hooks

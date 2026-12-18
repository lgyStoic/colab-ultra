"""INT8 projection layout, dispatch, and end-to-end cache parity."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.nn import functional as F

from qwen21_infer import QwenImage21TurboPipeline, quantize_dit_int8
from qwen21_infer.ops.quant import Int8ConvRotLinear, Int8DynamicLinear, quantize_activation_rowwise
from qwen21_infer.runtime.compile import compile_dit
from shared_ops.convrot import Int8ConvRotLinear as SharedInt8ConvRotLinear


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA cuBLASLt"))])
@pytest.mark.parametrize("rows,k,n", [(16, 64, 32), (24, 64, 32), (24, 63, 32), (24, 64, 31)])
def test_dynamic_linear(device, rows, k, n):
    torch.manual_seed(43)
    dtype = torch.float16 if device == "cuda" else torch.float32
    linear = nn.Linear(k, n, bias=False, device=device, dtype=dtype)
    layer = Int8DynamicLinear.from_linear(linear)
    assert set(dict(layer.named_buffers())) == {"weight", "weight_scale"}
    assert layer.weight.is_contiguous() and layer.weight.dtype == torch.int8
    assert layer.weight_scale.shape == (n,) and layer.weight_scale.dtype == torch.float32
    x = torch.randn(2, rows // 2, k, device=device, dtype=dtype)
    with patch.object(torch, "_int_mm", wraps=torch._int_mm) as mm:
        actual = layer(x)
    assert actual.shape == (2, rows // 2, n) and actual.dtype == x.dtype
    assert F.cosine_similarity(actual.flatten().float(), linear(x).flatten().float(), dim=0) > 0.999
    if device == "cuda" and rows > 16 and k % 8 == n % 8 == 0:
        lhs, rhs = mm.call_args.args
        assert lhs.is_contiguous() and rhs.stride() == (1, k)
        mm.assert_called_once()
    else:
        mm.assert_not_called()
        w = (layer.weight.float() * layer.weight_scale[:, None]).to(dtype)
        torch.testing.assert_close(actual, F.linear(x, w))


def test_activation_scales_and_bias():
    x = torch.tensor([[0., 0., 0.], [-2., 0., 2.], [1., -1., 0.]])
    quantized, scale = quantize_activation_rowwise(x)
    torch.testing.assert_close(scale, torch.tensor([[1e-12], [2.], [1.]]) / 127, rtol=0, atol=0)
    assert quantized.dtype == torch.int8 and quantized.tolist() == [[0, 0, 0], [-127, 0, 127], [127, -127, 0]]
    with pytest.raises(ValueError, match="bias"):
        Int8DynamicLinear.from_linear(nn.Linear(8, 8))


@pytest.mark.parametrize("convrot", [False, True])
def test_quantized_regional_kv_parity(dit, vae, convrot):
    preserved = {name: param for name, param in dit.named_parameters() if not name.startswith("transformer_blocks.")}
    assert quantize_dit_int8(dit, convrot=convrot, group_size=16) is dit
    assert all(dit.get_parameter(name) is param for name, param in preserved.items())
    for block in dit.transformer_blocks:
        for name in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0",
                     "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"):
            layer = block.get_submodule(name)
            assert type(layer) is Int8ConvRotLinear is SharedInt8ConvRotLinear
            assert layer.convrot is convrot and layer.convrot_groupsize == 16
            assert layer.weight.dtype == torch.int8 and layer.weight_scale.dtype == torch.float32
    pipe = QwenImage21TurboPipeline(dit, vae)
    inputs = dict(prompt_embeds=torch.randn(1, 5, 12), height=32, width=32, seed=7,
                  output_type="latent", sigmas=(1., 0.5))
    eager = pipe(**inputs, use_kv_cache=False)
    torch._dynamo.reset()
    compile_dit(dit, "regional", backend="eager", fullgraph=True)
    for cached in (False, True):
        torch.testing.assert_close(pipe(**inputs, use_kv_cache=cached), eager, atol=1e-5, rtol=0)


def test_shared_and_h3_operator_namespaces():
    from h3_infer.ops import Int8ConvRotLinear as H3Int8ConvRotLinear

    module = H3Int8ConvRotLinear(4, 2, convrot_groupsize=4)
    module.weight.fill_(7)
    module.weight_scale.fill_(0.1)
    x = torch.randn(3, 4)
    expected = torch.ops.shared_ops.int8_convrot_linear(x, module.weight, module.weight_scale, None, True, 4)
    actual = torch.ops.h3_infer.int8_convrot_linear(
        x, module.weight, module.weight_scale, None, convrot=True, convrot_groupsize=4,
    )
    torch.testing.assert_close(module(x), expected)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("override", [False, True])
def test_sync_shared_ops(tmp_path, monkeypatch, override):
    from shared_ops import convrot

    # The Drive hub is local here, so the CLI's network dependencies are unnecessary.
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setitem(sys.modules, "colab_ultra.drive",
                        SimpleNamespace(scripts_target=lambda hub: Path(hub) / "scripts"))
    spec = spec_from_file_location("colab_ultra._staging_test", root / "colab_ultra" / "staging.py")
    staging = module_from_spec(spec)
    spec.loader.exec_module(staging)

    hub = tmp_path / "hub"
    hub.mkdir()
    source = Path(convrot.__file__).parent
    if override:
        source = tmp_path / "override"
        source.mkdir()
        (source / "__init__.py").write_text('"""Shared operator override."""\n')
        (source / "convrot.py").write_text('"""Custom ConvRot source."""\n')
        monkeypatch.setenv("SHARED_OPS_SOURCE", str(source))
    else:
        monkeypatch.delenv("SHARED_OPS_SOURCE", raising=False)
    destination = hub / "scripts" / "shared_ops"
    destination.mkdir(parents=True)
    stale = destination / "old.py"
    stale.write_text("pass\n")
    assert staging.sync_remote(hub) == hub / "scripts" / "cu_remote"
    for name in ("__init__.py", "convrot.py"):
        assert (destination / name).read_bytes() == (source / name).read_bytes()
    assert not stale.exists()
    kaggle_root = tmp_path / "kaggle"
    exec(staging.kaggle_runtime_code().replace("/content/drive/MyDrive/ColabUltra/scripts", str(kaggle_root)), {})
    assert (kaggle_root / "cu_remote" / "__init__.py").is_file()
    for name in ("__init__.py", "convrot.py"):
        assert (kaggle_root / "shared_ops" / name).read_bytes() == (source / name).read_bytes()

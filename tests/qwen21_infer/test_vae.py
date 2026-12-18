"""Single-frame RGBA reconstruction, spatial tiling and release checkpoint parity."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from qwen21_infer import QwenImage21VAE
from qwen21_infer.models.vae import QwenImage21AvgDown3D, QwenImage21DupUp3D, _patchify, _unpatchify


@torch.no_grad()
def test_encode_decode_and_normalize(vae):
    x = torch.rand(2, 4, 1, 32, 48) * 2 - 1
    z = vae.encode_mode(x)
    assert z.shape == (2, 4, 1, 8, 12)
    torch.testing.assert_close(vae.denormalize_latents(vae.normalize_latents(z)), z)
    out = vae.decode(z)
    assert out.shape == x.shape
    assert out.min() >= -1 and out.max() <= 1


@pytest.mark.parametrize("first_chunk", [False, True])
def test_channels_last_spatial_transforms(first_chunk):
    x = torch.randn(2, 4, 3, 8, 10)
    x_last = x.to(memory_format=torch.channels_last_3d)
    down = QwenImage21AvgDown3D(4, 8, 2, 2)
    up = QwenImage21DupUp3D(8, 4, 2, 2)
    down_last = down(x_last)
    up_last = up(down_last, first_chunk=first_chunk)
    patches = _patchify(x_last, 2)
    reconstructed = _unpatchify(patches, 2)
    for result in (down_last, up_last, patches, reconstructed):
        assert result.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(down_last, down(x))
    torch.testing.assert_close(up_last, up(down(x), first_chunk=first_chunk))
    torch.testing.assert_close(patches, _patchify(x, 2))
    torch.testing.assert_close(reconstructed, x)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@torch.no_grad()
def test_enable_channels_last(vae, device):
    vae.to(device)
    x = torch.rand(1, 4, 1, 32, 48, device=device)
    z = vae.encode_mode(x)
    decoded = vae.decode(z)
    vae.enable_channels_last()
    assert vae._channels_last
    for conv in vae.modules():
        if isinstance(conv, torch.nn.Conv2d):
            assert conv.weight.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(vae.encode_mode(x), z)
    torch.testing.assert_close(vae.decode(z), decoded)
    vae.enable_channels_last(False)
    assert not vae._channels_last
    with torch.device("meta"):
        meta_vae = QwenImage21VAE(vae.config)
    meta_vae.enable_channels_last()
    assert meta_vae._channels_last and meta_vae.encoder.conv_in.weight.is_meta


@torch.no_grad()
def test_tiled_decode_and_encode(vae):
    x = torch.rand(1, 4, 1, 32, 40)
    z = vae.encode_mode(x)
    untiled = vae.decode(z)
    vae.enable_tiling(64, 64, 48, 48)
    torch.testing.assert_close(vae.tiled_decode(z), untiled, rtol=0, atol=0)
    torch.testing.assert_close(vae.tiled_encode(x), z, rtol=0, atol=0)

    # An irregular final row and column exercise clipped overlap in both directions.
    vae.enable_tiling(24, 24, 16, 16)
    encoded = vae.encode_mode(x)
    decoded = vae.decode(z)
    assert encoded.shape == z.shape and decoded.shape == x.shape
    assert torch.isfinite(encoded).all() and decoded.abs().max() <= 1
    assert not torch.equal(decoded, untiled)
    # Interior attention and convolution see a smaller context in overlapping tiles.
    assert (decoded - untiled).abs().mean() < 0.15


def test_release_weight_shapes():
    # Exact names and shapes from the released VAE safetensors header.
    shapes = json.loads(Path(__file__).with_name("vae_shapes.json").read_text())
    with torch.device("meta"):
        state = QwenImage21VAE().state_dict()
    assert len(state) == 238
    assert {k: list(v.shape) for k, v in state.items()} == shapes


@torch.no_grad()
def test_diffusers_tiled_reference_values(vae):
    # Sampled from AutoencoderKLQwenImage21 0.42.1 with the same weights and overlapping tiles.
    torch.manual_seed(323)
    x = torch.rand(1, 4, 1, 32, 40) * 2 - 1
    z = torch.rand(1, 4, 1, 8, 10)
    vae.enable_tiling(24, 24, 16, 16)
    enc = vae.encode_mode(x).flatten()[::40]
    dec = vae.decode(z).flatten()[::640]
    torch.testing.assert_close(enc, torch.tensor([0.13487610, 0.18939212, 0.31334925, 0.16534859,
                                                  0.27591383, 0.13744915, 0.33207992, 0.36248162]), atol=1e-5, rtol=0)
    torch.testing.assert_close(dec, torch.tensor([-0.18424711, -0.09435695, -0.39997569, -0.28289282,
                                                 0.08551122, -0.18593849, 0.25725582, 0.53208756]), atol=1e-5, rtol=0)

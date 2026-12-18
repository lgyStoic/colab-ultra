"""Small CPU fixtures shared by the standalone engine tests."""

import importlib.util
import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engines"))


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Retain test isolation without loading the parent suite's Kaggle backend."""
    def reject(*args, **kwargs):
        pytest.fail("Unexpected network access in offline test")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    if importlib.util.find_spec("torch") is None:
        yield
        return
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def dit():
    import torch
    from qwen21_infer import QwenImage21DiT, QwenImage21DiTConfig

    torch.manual_seed(17)
    config = QwenImage21DiTConfig(in_channels=4, out_channels=4, num_layers=3, num_attention_heads=2,
                                  attention_head_dim=8, axes_dims_rope=(2, 4, 2), context_in_dim=12)
    return QwenImage21DiT(config).eval()


@pytest.fixture
def vae():
    import torch
    from qwen21_infer import QwenImage21VAE, QwenImage21VAEConfig

    torch.manual_seed(23)
    config = QwenImage21VAEConfig(base_dim=4, decoder_base_dim=8, z_dim=4, dim_mult=(1, 2, 2),
                                  num_res_blocks=1, temperal_downsample=(False, True),
                                  scale_factor_spatial=4, latents_mean=(0.1, 0.2, 0.3, 0.4),
                                  latents_std=(2.0, 3.0, 4.0, 5.0))
    return QwenImage21VAE(config).eval()

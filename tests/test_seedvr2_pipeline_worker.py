"""Run the SeedVR2 recipe against local Drive-shaped shards and tiny CPU models."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from colab_ultra import staging
from recipes import seedvr2_pipeline_worker as worker


@pytest.fixture(autouse=True)
def local_worker(monkeypatch):
    for name in ("COLAB_ULTRA_KAGGLE", "COLAB_ULTRA_DRIVE_TOKEN", "DRIVE_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("role", worker.ROLES)
def test_dry_run(role, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(worker, "_runtime_dependencies", Mock(side_effect=AssertionError))
    assert worker.main(["--role", role, "--worker-id", "t4", "--dry-run"]) == 0
    assert f"role={role} worker_id=t4 run_name=seedvr2" in capsys.readouterr().out


def test_bad_cli_tile_geometry_and_role(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="multiples of 16"):
        worker.main(["--role", "all", "--tile-size", "31", "--dry-run"])
    with pytest.raises(SystemExit):
        worker.main(["--role", "unsupported"])


class TinyCodec:
    def encode(self, x):
        from torch.nn import functional as F

        return F.avg_pool2d(x, 8).repeat(1, 6, 1, 1)[:, :16]

    def decode(self, z):
        from torch.nn import functional as F

        return F.interpolate(z[:, :3], scale_factor=8, mode="nearest")


def test_all_stages_through_shard_archives(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    Image = pytest.importorskip("PIL.Image")
    code = tmp_path / "code"
    code.mkdir()
    (tmp_path / "data").mkdir()
    Image.new("RGB", (41, 23), (101, 77, 54)).save(tmp_path / "data/input.png")
    (code / "prompts.json").write_text(json.dumps([dict(slug="photo", input_image="data/input.png", seed=42)]))
    (code / "pipeline_worker.json").write_text(json.dumps(dict(tile_size=32, overlap=16, scale=2,
                                                               grading_strength=1, run_name="upscale")))
    monkeypatch.chdir(code)
    monkeypatch.setattr(worker, "_runtime_dependencies", lambda: None)
    calls = []

    class Denoiser:
        def denoise(self, latent, noise):
            assert noise.shape == latent.shape
            return latent

    def load(role, cfg, directory):
        calls.append(role)
        return Denoiser() if role == "dit" else TinyCodec()

    monkeypatch.setattr(worker, "_load_engine", load)
    assert worker.main(["--role", "all", "--worker-id", "cpu"]) == 0
    assert calls == ["embed", "dit", "vae"]
    run = tmp_path / "runs/upscale"
    for folder in ("embeds", "latents"):
        unpacked = tmp_path / folder
        worker.shards.unpack_shard_tar(run / folder / "shard_00.tar", unpacked)
        payload = torch.load(unpacked / "photo.pt", weights_only=True)
        assert payload["seed"] == 42 and payload["latent"].shape == (1, 16, 6, 12)
    with Image.open(run / "photo.png") as im:
        assert im.size == (82, 46) and im.getpixel((81, 45)) == (101, 77, 54)
    monkeypatch.setattr(TinyCodec, "encode", Mock(side_effect=AssertionError))
    assert worker.main(["--role", "all", "--worker-id", "resume"]) == 0


def test_all_stops_after_failed_embed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stage = Mock(return_value=1)
    monkeypatch.setattr(worker, "_stage", stage)
    monkeypatch.setattr(worker, "_runtime_dependencies", lambda: None)
    assert worker.main(["--role", "all"]) == 1
    assert [c.args[0] for c in stage.call_args_list] == ["embed"]


def test_dual_t4_launch_and_error_cleanup(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    checkpoint = tmp_path / "model.safetensors"
    monkeypatch.setattr(worker, "_checkpoint", Mock(return_value=checkpoint))
    embed, vae = Mock(), Mock()
    embed.poll.return_value = 4
    vae.poll.return_value = None
    popen = Mock(side_effect=[embed, vae])
    monkeypatch.setattr(worker.subprocess, "Popen", popen)
    assert worker._embed_vae("dual", {}, tmp_path, ["--shard-range", "2-3"]) == 4
    for call, role, device in zip(popen.call_args_list, ("embed", "vae"), ("5", "3"), strict=True):
        command = call.args[0]
        assert command[command.index("--role") + 1] == role and "--shard-range" in command
        assert command[-2:] == ["--vae-path", str(checkpoint)]
        assert call.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == device
    vae.terminate.assert_called_once()
    vae.wait.assert_called_once()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,3"


def test_single_gpu_embed_vae(monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "_dual_gpu_devices", lambda: ())
    stage = Mock(return_value=0)
    monkeypatch.setattr(worker, "_stage", stage)
    assert worker._embed_vae("one", {}, tmp_path, []) == 0
    assert [c.args[0] for c in stage.call_args_list] == ["embed", "vae"]


def test_checkpoint_staging_uses_fresh_token_and_local_override(tmp_path, monkeypatch):
    token_path = tmp_path / "token"
    token_path.write_text("refreshed")
    monkeypatch.setattr(worker, "DRIVE_TOKEN_FILE", token_path)
    monkeypatch.setenv("DRIVE_ACCESS_TOKEN", "previous")
    seen = []

    def ensure(model, variant, files, *, to):
        seen.append((model, variant, files, os.environ["DRIVE_ACCESS_TOKEN"]))
        return {name: to / name for name in files}

    monkeypatch.setattr(worker.models, "ensure", ensure)
    assert worker._checkpoint("dit", worker.DEFAULTS, tmp_path).name == worker.DIT_FILE
    assert seen == [("seedvr2-7b-sharp", "fp8-mixed", {worker.DIT_FILE: f"hf://AInVFX/SeedVR2_comfyUI/{worker.DIT_FILE}"},
                     "refreshed")]
    assert os.environ["DRIVE_ACCESS_TOKEN"] == "previous"
    assert worker._checkpoint("vae", {"vae_path": "token"}, tmp_path) == token_path


def test_sync_seedvr2_override_and_importable_remote_tiling(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    source = tmp_path / "source"
    source.mkdir()
    (source / "__init__.py").write_text("synced = True")
    monkeypatch.setenv("SEEDVR2_INFER_SOURCE", str(source))
    monkeypatch.setattr(staging, "scripts_target", lambda hub: scripts)
    target = staging.sync_remote()
    assert (scripts / "seedvr2_infer/__init__.py").read_text() == "synced = True"
    assert (target / "tiling.py").read_bytes() == (staging.RUNTIME / "tiling.py").read_bytes()
    script = staging.kaggle_runtime_code()
    assert "seedvr2_infer/__init__.py" in script and "cu_remote/tiling.py" in script
    monkeypatch.syspath_prepend(str(scripts))
    pytest.importorskip("torch")
    from cu_remote import tiling
    assert tiling.GridSpec(2, 3, 4).width == 3
    for name in ("cu_remote.tiling", "cu_remote"):
        sys.modules.pop(name, None)


def test_env_worker_role_flows_into_configure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLAB_ULTRA_WORKER_ROLE", "dit")
    seen = []

    def fake_configure(cfg, args, role):
        seen.append(role)

    monkeypatch.setattr(worker.shard_worker, "configure", fake_configure)
    assert worker.main(["--worker-id", "l4", "--dry-run"]) == 0
    assert seen == ["dit"]


def test_denoise_batch_chunks_tiles_and_matches_single_item():
    torch = pytest.importorskip("torch")
    from colab_ultra.remote import tiling

    seen_batches = []

    class FakeDiT:
        def denoise(self, latent, noise):
            seen_batches.append(latent.shape[0])
            return latent + 0.25 * noise

    items = [
        ({"slug": "a"}, {"latent": torch.randn(1, 16, 8, 8), "seed": 1}),
        ({"slug": "b"}, {"latent": torch.randn(1, 16, 8, 8), "seed": 2}),
        ({"slug": "c"}, {"latent": torch.randn(1, 16, 6, 6), "seed": 3}),
    ]
    base_cfg = {**worker.DEFAULTS, "tile_size": 32, "overlap": 16, "dit_batch_size": 1}
    ref = worker._denoise_batch(FakeDiT(), tiling, base_cfg, items, lambda *_: None)

    seen_batches.clear()
    batched_cfg = {**base_cfg, "dit_batch_size": 2}
    out = worker._denoise_batch(FakeDiT(), tiling, batched_cfg, items, lambda *_: None)
    # 4x4 latent tiles at stride 2 produce 9 + 9 + 4 equal-sized tiles.
    assert seen_batches == [2] * 11
    for r, o in zip(ref, out, strict=True):
        torch.testing.assert_close(o["latent"], r["latent"])


def test_cli_dit_batch_size_and_no_quant_txt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="dit_batch_size"):
        worker.main(["--role", "dit", "--dit-batch-size", "0", "--dry-run"])

    seen = []
    monkeypatch.setattr(worker, "_runtime_dependencies", lambda: None)
    monkeypatch.setattr(worker, "_stage", lambda role, wid, cfg, code: seen.append(cfg) or 0)
    assert worker.main(["--role", "dit", "--dit-batch-size", "4", "--no-quant-txt",
                        "--quant-mode", "fp8_e4m3"]) == 0
    assert seen[0]["dit_batch_size"] == 4 and seen[0]["quant_txt"] is False
    assert seen[0]["quant_mode"] == "fp8_e4m3"

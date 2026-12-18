"""Offline contracts for the Qwen shard worker, including cross-VM artifact handoffs."""

import json
import os
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from threading import Barrier, current_thread, main_thread
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recipes import qwen21_pipeline_worker as worker


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def reject(*args, **kwargs):
        pytest.fail("Unexpected network connection")

    monkeypatch.setattr(socket.socket, "connect", reject)
    monkeypatch.setenv("HOME", str(tmp_path))
    for key in os.environ.copy():
        if key.startswith("COLAB_ULTRA_") or key in ("DRIVE_ACCESS_TOKEN", "CU_DRY_RUN"):
            monkeypatch.delenv(key)
    monkeypatch.setattr(worker, "WORKER_ENV_FILE", tmp_path / "worker.json")
    monkeypatch.syspath_prepend(str(ROOT / "engines"))


@pytest.mark.parametrize("role", worker.ROLES)
@pytest.mark.parametrize("env_dry_run", [False, True])
def test_dry_run(tmp_path, role, env_dry_run):
    args = [sys.executable, "-IS", worker.__file__, "--worker-id", "offline"]
    env = {**os.environ, "COLAB_ULTRA_KAGGLE": "1", "DRIVE_ACCESS_TOKEN": "unused"}
    if env_dry_run:
        env.update(CU_DRY_RUN="1", COLAB_ULTRA_WORKER_ROLE=role)
    else:
        args.extend(["--dry-run", "--role", role])
    run = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, check=True, text=True)
    assert f"role={role} worker_id=offline" in run.stdout
    assert "qwen21_pipe_demo" in run.stdout
    assert '"shard_size": 100' in run.stdout
    assert all(pattern in run.stdout for pattern in worker._model_scope(role))
    assert '"compile_mode": "none"' in run.stdout
    assert '"dit_quant": "none"' in run.stdout


@pytest.mark.parametrize(("config", "error"), [
    ({"run_name": ".."}, "run_name"),
    ({"vae_tiling": "true"}, "vae_tiling"), ({"vae_tiling": 1}, "vae_tiling"),
    ({"embed_max_vram_gb": 0}, "embed_max_vram_gb"), ({"embed_max_vram_gb": True}, "embed_max_vram_gb"),
    ({"embed_max_vram_gb": "nan"}, "embed_max_vram_gb"), ({"output_format": "gif"}, "output_format"),
    ({"vae_device": "cuda:-1"}, "vae_device"), ({"compile_mode": "fast"}, "compile_mode"),
    ({"dit_quant": "int4"}, "dit_quant"),
    ({"lora_path": "  "}, "lora_path"), ({"lora_path": 5}, "lora_path"),
    ({"lora_scale": "nan"}, "lora_scale"), ({"lora_scale": True}, "lora_scale"),
    ({"lora_scale": None}, "lora_scale"),
    ({"vae_upload_workers": 0}, "vae_upload_workers"), ({"vae_upload_workers": True}, "vae_upload_workers"),
    ({"vae_upload_workers": 2.5}, "vae_upload_workers"),
])
def test_settings_invalid(tmp_path, config, error):
    (tmp_path / "pipeline_worker.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=error):
        worker._settings(tmp_path)


def test_worker_configuration(tmp_path, monkeypatch):
    worker.WORKER_ENV_FILE.write_text('{"worker_id":"file-id","role":"vae"}')
    assert worker.resolve_worker() == ("vae", "file-id")
    monkeypatch.setenv("COLAB_ULTRA_WORKER_ROLE", "embed")
    assert worker.resolve_worker(worker_id="cli-id") == ("embed", "cli-id")
    (tmp_path / "pipeline_worker.json").write_text('{"vae_tiling": false, "output_format": "JPEG"}')
    monkeypatch.setenv("COLAB_ULTRA_EMBED_MAX_VRAM_GB", "10.5")
    monkeypatch.setenv("COLAB_ULTRA_VAE_DEVICE", "cuda:1")
    settings = worker._settings(tmp_path)
    assert (settings["vae_tiling"], settings["output_format"], settings["embed_max_vram_gb"],
            settings["vae_device"]) == (False, "jpeg", 10.5, "cuda:1")


def test_quantization_override(tmp_path, monkeypatch):
    (tmp_path / "pipeline_worker.json").write_text('{"dit_quant": "int8"}')
    assert worker._settings(tmp_path)["dit_quant"] == "int8"
    monkeypatch.setenv("COLAB_ULTRA_DIT_QUANT", "int8_convrot")
    assert worker._settings(tmp_path)["dit_quant"] == "int8_convrot"
    monkeypatch.setenv("COLAB_ULTRA_DIT_QUANT", "none")
    assert worker._settings(tmp_path)["dit_quant"] == "none"
    monkeypatch.setenv("COLAB_ULTRA_DIT_QUANT", "float8")
    with pytest.raises(ValueError, match="dit_quant"):
        worker._settings(tmp_path)


def test_lora_settings_override(tmp_path, monkeypatch):
    defaults = worker._settings(tmp_path)
    assert (defaults["lora_path"], defaults["lora_scale"]) == (None, 1.0)
    (tmp_path / "pipeline_worker.json").write_text('{"lora_path":"models/a.safetensors","lora_scale":0.4}')
    settings = worker._settings(tmp_path)
    assert (settings["lora_path"], settings["lora_scale"]) == ("models/a.safetensors", 0.4)
    monkeypatch.setenv("COLAB_ULTRA_LORA_PATH", "models/b.safetensors")
    monkeypatch.setenv("COLAB_ULTRA_LORA_SCALE", "-0.75")
    settings = worker._settings(tmp_path)
    assert (settings["lora_path"], settings["lora_scale"]) == ("models/b.safetensors", -0.75)
    monkeypatch.setenv("COLAB_ULTRA_LORA_SCALE", "inf")
    with pytest.raises(ValueError, match="lora_scale"):
        worker._settings(tmp_path)


@pytest.mark.parametrize("absolute", [False, True])
def test_load_dit_forwards_lora(tmp_path, monkeypatch, absolute):
    torch = pytest.importorskip("torch")
    from qwen21_infer import QwenImage21TurboPipeline

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loader = Mock(return_value=SimpleNamespace(scheduler=SimpleNamespace(num_inference_steps=8)))
    monkeypatch.setattr(QwenImage21TurboPipeline, "from_pretrained", loader)
    code = tmp_path / "project" / "code"
    relative = "adapters/edit.safetensors"
    path = code.parent / relative
    if absolute:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"adapter")
    fetch = Mock(return_value=path)
    monkeypatch.setattr(worker, "_wait_for_artifact", fetch)
    settings = {**worker.DEFAULTS, "lora_path": str(path) if absolute else relative, "lora_scale": 0.25,
                "use_kv_cache": False}
    worker._load_dit(settings, tmp_path / "bf16", code)
    assert loader.call_args.kwargs["lora_path"] == path
    assert loader.call_args.kwargs["lora_scale"] == 0.25
    if absolute:
        fetch.assert_not_called()
    else:
        fetch.assert_called_once_with(code.parent, relative, settings["drive_wait_sec"])


def test_lora_training_dry_run(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "sample.pt").touch()
    model = tmp_path / "model"
    (model / "transformer").mkdir(parents=True)
    (model / "transformer" / "config.json").touch()
    convrot = tmp_path / "convrot.safetensors"
    convrot.touch()
    output = tmp_path / "output"
    command = [sys.executable, "-IS", str(ROOT / "recipes" / "qwen21_lora_train.py"), "--dry-run",
               "--cache-dir", str(cache), "--output-dir", str(output), "--model-dir", str(model),
               "--dit-checkpoint", str(convrot)]
    run = subprocess.run(command, cwd=tmp_path, capture_output=True, check=True, text=True)
    assert "training plan (dry run)" in run.stdout
    plan = json.loads(run.stdout.split("\n", 1)[1])
    assert plan["samples"] == 1 and plan["tasks"] == ["T2I", "I2I (single and multi-reference)"]
    assert plan["attention_backend"] == "sdpa" and plan["gradient_checkpointing"] and plan["kv_cache"] is None
    assert plan["dit_quant"] == "int8_convrot" and plan["dit_checkpoint"] == str(convrot)
    assert not output.exists()
    bad = subprocess.run([*command, "--rank", "0"], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 2 and "--rank must be positive" in bad.stderr
    convrot.unlink()
    bad = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 2 and "Checkpoint does not exist" in bad.stderr


def test_vae_upload_workers_override(tmp_path, monkeypatch):
    assert worker._settings(tmp_path)["vae_upload_workers"] == 3
    (tmp_path / "pipeline_worker.json").write_text('{"vae_upload_workers": 2}')
    assert worker._settings(tmp_path)["vae_upload_workers"] == 2
    monkeypatch.setenv("COLAB_ULTRA_VAE_UPLOAD_WORKERS", "1")
    assert worker._settings(tmp_path)["vae_upload_workers"] == 1
    monkeypatch.setenv("COLAB_ULTRA_VAE_UPLOAD_WORKERS", "2.5")
    with pytest.raises(ValueError, match="vae_upload_workers"):
        worker._settings(tmp_path)


@pytest.mark.parametrize("config,env,flags,expected", [
    ({}, {}, [], 3),
    ({"vae_upload_workers": 5}, {}, [], 5),
    ({"vae_upload_workers": 5, "save_workers": 2}, {}, [], 2),
    ({"vae_upload_workers": 5}, {"COLAB_ULTRA_SAVE_WORKERS": "0"}, [], 0),
    ({}, {"COLAB_ULTRA_SAVE_WORKERS": "0"}, ["--save-workers", "1"], 1),
])
def test_vae_save_worker_precedence(tmp_path, monkeypatch, config, env, flags, expected):
    import argparse

    (tmp_path / "pipeline_worker.json").write_text(json.dumps(config))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("COLAB_ULTRA_PREFETCH_WORKERS", "3")
    monkeypatch.setenv("COLAB_ULTRA_SHARD_PREFETCH", "2")
    parser = argparse.ArgumentParser()
    worker.shard_worker.add_arguments(parser)
    settings = worker._settings(tmp_path, dry_run=True)
    worker.shard_worker.configure(settings, parser.parse_args(flags), "embed_vae")
    child = parser.parse_args(worker.shard_worker.child_arguments(settings))
    settings = worker._settings(tmp_path, dry_run=True)
    worker.shard_worker.configure(settings, child, "vae")
    assert settings["save_workers"] == expected
    assert settings["prefetch_workers"] == 3 and settings["shard_prefetch"] == 2


@pytest.mark.parametrize("sm,backend,installed,expected", [
    (8, "auto", False, True), (9, "sageattention", False, True), (8, "auto", True, False),
    (7, "auto", False, False), (8, "sdpa", False, False),
])
def test_sageattention_install(tmp_path, monkeypatch, sm, backend, installed, expected):
    torch = pytest.importorskip("torch")
    from qwen21_infer import QwenImage21TurboPipeline

    pipe = SimpleNamespace(scheduler=SimpleNamespace(num_inference_steps=8))
    loader = Mock(return_value=pipe)
    monkeypatch.setattr(QwenImage21TurboPipeline, "from_pretrained", loader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (sm, 0))
    monkeypatch.setattr(worker.importlib.util, "find_spec", lambda name: object() if installed else None)
    install = Mock(return_value=SimpleNamespace(returncode=0))
    invalidate = Mock()
    monkeypatch.setattr(worker.subprocess, "run", install)
    monkeypatch.setattr(worker.importlib, "invalidate_caches", invalidate)
    worker._load_dit({**worker.DEFAULTS, "attention_backend": backend, "dit_quant": "int8", "use_kv_cache": False},
                     tmp_path)
    assert loader.call_args.kwargs["quantization"] == "int8"
    if expected:
        install.assert_called_once_with([sys.executable, "-m", "pip", "install", "-q", "sageattention==1.0.6"])
        invalidate.assert_called_once_with()
    else:
        install.assert_not_called()
        invalidate.assert_not_called()


@pytest.mark.parametrize(("role", "groups"), [
    ("embed", ["processor", "text_encoder"]), ("dit", ["scheduler", "transformer", "vae"]),
    ("vae", ["vae"]), ("embed_vae", ["processor", "text_encoder", "vae"]),
])
def test_stage_models(monkeypatch, tmp_path, role, groups):
    from colab_ultra.remote import models

    variant = tmp_path.joinpath(*worker.IMAGE_GROUP)
    variant.mkdir(parents=True)
    files = {f"{name}/test": {} for name in ("processor", "text_encoder", "scheduler", "transformer", "vae", "unused")}
    files.update({"model_index.json": {"source": "https://mirror.example/index"}, "readme.md": {}})
    models.write_manifest(variant, {"model": worker.IMAGE_GROUP[0], "variant": "bf16", "files": files})
    monkeypatch.setattr(models, "variant_dir", lambda *args: variant)
    ensure = Mock()
    monkeypatch.setattr(models, "ensure", ensure)
    root = worker._stage_models(worker._model_scope(role))
    expected = {f"{g}/test": f"hf://Qwen/Qwen-Image-2.1-Turbo/{g}/test" for g in groups}
    expected["model_index.json"] = "https://mirror.example/index"
    ensure.assert_called_once_with(*worker.IMAGE_GROUP, expected, to=root.joinpath(*worker.IMAGE_GROUP))


def test_stage_int8_convrot_dit(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from colab_ultra.remote import models
    from qwen21_infer import QwenImage21TurboPipeline

    variant = tmp_path.joinpath(*worker.IMAGE_GROUP)
    names = ("model_index.json", "scheduler/config.json", "transformer/config.json", "vae/weights.safetensors")
    files = dict.fromkeys((*names, "transformer/bf16.safetensors", "text_encoder/weights.safetensors"), {})
    models.write_manifest(variant, {"model": worker.IMAGE_GROUP[0], "variant": variant.name, "files": files})
    monkeypatch.setattr(models, "variant_dir", lambda *group: tmp_path.joinpath(*group))
    ensure = Mock()
    monkeypatch.setattr(models, "ensure", ensure)
    scope = worker._model_scope("dit", "int8_convrot")
    root = worker._stage_models(scope, "int8_convrot")
    bf16_dir = root.joinpath(*worker.IMAGE_GROUP)
    convrot_dir = root.joinpath(*worker.INT8_CONVROT_GROUP)
    filename = worker.INT8_CONVROT_FILENAME
    assert ensure.call_args_list == [
        call(*worker.IMAGE_GROUP, {name: f"hf://Qwen/Qwen-Image-2.1-Turbo/{name}" for name in names}, to=bf16_dir),
        call(*worker.INT8_CONVROT_GROUP, {filename: f"hf://Comfy-Org/Qwen-Image-2.1/diffusion_models/{filename}"},
             to=convrot_dir),
    ]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pipe = SimpleNamespace(scheduler=SimpleNamespace(num_inference_steps=8))
    loader = Mock(return_value=pipe)
    monkeypatch.setattr(QwenImage21TurboPipeline, "from_pretrained", loader)
    settings = {**worker.DEFAULTS, "dit_quant": "int8_convrot", "use_kv_cache": False}
    assert worker._load_dit(settings, bf16_dir) == (pipe, "sdpa")
    assert loader.call_args.args == (bf16_dir,)
    assert loader.call_args.kwargs["dit_checkpoint"] == convrot_dir / filename


@pytest.mark.parametrize(("vram", "override", "cap"), [(16.5, None, "12GiB"), (24, None, None), (24, 10.5, "10.5GiB")])
def test_embed_cuda_budget(tmp_path, monkeypatch, vram, override, cap):
    torch = pytest.importorskip("torch")
    from qwen21_infer.runtime import text_encoder

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=vram * 1024**3))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    monkeypatch.setattr(worker, "_package_version", lambda _: "5.0.0")
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=20 << 30)))
    encoder = Mock()
    monkeypatch.setattr(text_encoder, "Qwen3VLPromptEncoder", encoder)
    worker._load_embed({"embed_max_vram_gb": override}, tmp_path)
    placement = {} if cap is None else {"device_map": "auto", "max_memory": {0: cap, "cpu": 20 << 30}}
    encoder.assert_called_once_with(tmp_path, device=torch.device("cuda"), dtype=torch.float16, **placement)


@pytest.mark.parametrize("count", [1, 2])
def test_combined_role(monkeypatch, tmp_path, count):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: count)))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    events = []

    def spawn(command, env):
        role, worker_id = command[-3], command[-1]
        events.append(("launch", role, worker_id, env.get("CUDA_VISIBLE_DEVICES"), env.get("COLAB_ULTRA_EMBED_MAX_VRAM_GB")))
        assert env["COLAB_ULTRA_STAGED_MODELS"] == str(tmp_path)

        def finish(*args):
            events.append(("exit", worker_id))
            return 0
        return SimpleNamespace(poll=finish, wait=finish)

    monkeypatch.setattr(worker.subprocess, "Popen", spawn)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    assert worker._launch_embed_vae(Path("worker.py"), tmp_path, "w", tmp_path, worker.DEFAULTS) == 0
    if count == 2:
        assert events[:4] == [("launch", "embed", "w-embed", "0", "12"), ("launch", "vae", "w-vae-1", "1", None),
                              ("exit", "w-embed"), ("launch", "vae", "w-vae-0", "0", None)]
    else:
        assert events == [("launch", "embed", "w-embed", None, None), ("exit", "w-embed"),
                          ("launch", "vae", "w-vae", None, None), ("exit", "w-vae")]


class MemoryDrive:
    def __init__(self):
        self.files = {}

    def upload(self, path, parts):
        self.files[tuple(parts)] = path.read_bytes()

    def folder(self, parts, **kwargs):
        return tuple(parts)

    def find(self, parent, name, **kwargs):
        key = (*parent, name)
        if key in self.files:
            return {"id": key, "size": len(self.files[key])}

    def list_folder(self, parent):
        return [dict(id=key, name=key[-1], size=len(data)) for key, data in self.files.items() if key[:-1] == parent]

    def download(self, entry, path, **kwargs):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.files[entry["id"]])


@pytest.mark.parametrize("api", [False, True])
def test_versioned_compile_cache(tmp_path, monkeypatch, api):
    local = tmp_path / "runtime1"
    drive_dir = tmp_path / "mount" / ".cache" / "qwen21_infer"
    drive_dir.parent.parent.mkdir()
    monkeypatch.setattr(worker, "COMPILE_CACHE_DIR", local)
    monkeypatch.setattr(worker, "DRIVE_COMPILE_CACHE_DIR", drive_dir)
    monkeypatch.setattr(worker, "_package_version", lambda name: "3.4.0")
    for var in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        monkeypatch.delenv(var, raising=False)
    if api:
        drive = MemoryDrive()
        monkeypatch.setattr(worker, "_Drive", lambda token: drive)
        monkeypatch.setenv("COLAB_ULTRA_KAGGLE", "1")
        monkeypatch.setenv("DRIVE_ACCESS_TOKEN", "test")
    torch_stub = SimpleNamespace(__version__="2.8.0+cu128", cuda=SimpleNamespace(get_device_capability=lambda _: (8, 0)))
    device = SimpleNamespace(type="cuda")
    archive, count = worker._configure_compile_cache(torch_stub, device)
    assert archive == drive_dir / "sm80_pt2.8.0_cu128_tr3.4.0.tar" and count == 0
    for var, name in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
        assert Path(os.environ[var]) == local / name
        (local / name / "kernel").write_bytes(name.encode())
    worker._save_compile_cache(archive, count)
    fresh = tmp_path / "runtime2"
    monkeypatch.setattr(worker, "COMPILE_CACHE_DIR", fresh)
    assert worker._configure_compile_cache(torch_stub, device) == (archive, 2)
    for name in ("inductor", "triton"):
        assert (fresh / name / "kernel").read_bytes() == name.encode()


def test_three_stage_handoff(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from safetensors.torch import save_file
    from qwen21_infer import (QwenImage21DiT, QwenImage21DiTConfig, QwenImage21TurboScheduleConfig,
                              QwenImage21VAE, QwenImage21VAEConfig)
    from qwen21_infer.runtime import text_encoder
    from shared_ops import inject_lora, save_lora

    torch.manual_seed(7)
    variant = tmp_path.joinpath("models", *worker.IMAGE_GROUP)
    dit = QwenImage21DiT(QwenImage21DiTConfig(
        num_layers=1, num_attention_heads=2, attention_head_dim=8, axes_dims_rope=(2, 4, 2), context_in_dim=12))
    vae = QwenImage21VAE(QwenImage21VAEConfig(
        base_dim=4, decoder_base_dim=8, dim_mult=(1, 2, 2), num_res_blocks=1,
        temperal_downsample=(False, True), scale_factor_spatial=4))
    for name, model in [("transformer", dit), ("vae", vae)]:
        directory = variant / name
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps(asdict(model.config)))
        save_file(model.state_dict(), directory / "diffusion_pytorch_model.safetensors")
    (variant / "model_index.json").write_text(json.dumps(asdict(QwenImage21TurboScheduleConfig())))

    calls = []

    def encode(prompt, condition_images=None):
        images = condition_images or []
        sizes = [image.size for image in images]
        calls.append((prompt, sizes))
        slots = [False] + [True] * sum(w * h // 64 for w, h in sizes) + [False]
        return torch.randn(1, len(slots), 12), torch.ones(1, len(slots), dtype=torch.long), torch.tensor([slots])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(text_encoder, "Qwen3VLPromptEncoder", lambda *args, **kwargs: encode)
    monkeypatch.setattr(worker, "_package_version", lambda name: "5.0")
    monkeypatch.setenv("COLAB_ULTRA_STAGED_MODELS", str(tmp_path / "models"))
    monkeypatch.setenv("DRIVE_ACCESS_TOKEN", "drive-token")
    monkeypatch.setenv("COLAB_ULTRA_KAGGLE", "1")
    drive = MemoryDrive()
    monkeypatch.setattr(worker, "_Drive", lambda token: drive)
    legacy_uploader = Mock(return_value=True)
    monkeypatch.setattr(worker, "_cu_upload_large_to_drive", legacy_uploader, raising=False)
    monkeypatch.setattr(worker.shard_io, "drive_client", lambda: drive)
    tasks = [
        {"slug": "text", "prompt": "glass"},
        {"slug": "text-copy", "prompt": "glass", "seed": 22},
        {"slug": "edit", "prompt": "glass", "edit_image": ["data/source.png", "data/source.png"]},
    ]
    drive.files[("ColabUltra", "project", "code", "prompts.json")] = json.dumps(tasks).encode()
    image_path = tmp_path / "source.png"
    Image.new("RGBA", (80, 24), (70, 10, 90, 82)).save(image_path)
    prefix = ("ColabUltra", "project")
    drive.upload(image_path, (*prefix, "data", "source.png"))
    adapter = tmp_path / "edit.safetensors"
    inject_lora(dit, target_modules=("to_q",), rank=2)
    with torch.no_grad():
        dit.transformer_blocks[0].attn.to_q.lora_B.weight.normal_(std=0.1)
    save_lora(dit, adapter)
    drive.upload(adapter, (*prefix, "adapters", adapter.name))
    drive.files[(*prefix, "code", "pipeline_worker.json")] = json.dumps(
        dict(run_name="test", height=34, width=49, output_resolution=32, poll_interval_sec=0.001, dit_batch_size=2,
             dit_quant="int8", lora_path="adapters/edit.safetensors", lora_scale=0.5)
    ).encode()
    for role in worker.STAGE_ROLES:
        # Each worker sees its own empty local filesystem at startup.
        code = tmp_path / role / "project" / "code"
        code.mkdir(parents=True)
        monkeypatch.chdir(code)
        assert worker.main(["--role", role, "--worker-id", f"w-{role}"]) == 0
        run = code.parent / "runs" / "test"
        if role == "embed":
            assert calls == [("glass", []), ("glass", [(64, 32), (64, 32)])]
        elif role == "dit":
            worker.shard_io.unpack_shard_tar(run / "latents/shard_00.tar", tmp_path / "inspection")
            for task in tasks:
                payload = torch.load(tmp_path / "inspection" / (task["slug"] + ".pt"), weights_only=True)
                assert payload["latents"].shape == (1, 8 * 12, 64)
                assert (payload["height"], payload["width"]) == (32, 48)
                assert len(payload["step_ms"]) == 8 and payload["prefill_ms"] == payload["step_ms"][0]
        else:
            for task in tasks:
                slug = task["slug"]
                output = code.parent / "runs" / "test" / f"{slug}.png"
                assert drive.files[(*prefix, "runs", "test", output.name)] == output.read_bytes()
                with Image.open(output) as image:
                    image.load()
                    assert image.format == "PNG" and image.mode == "RGBA" and image.size == (48, 32)
                    assert image.getchannel("A").getextrema()[0] < 255
                stats = json.loads(drive.files[(*prefix, "runs", "test", f"{slug}.json")])
                assert stats["output_size"] == [48, 32] and stats["file"] == output.name
                assert stats["seed"] == task.get("seed", 100) and stats["vae_worker"] == "w-vae"
                assert stats["embed_cache_hit"] == (slug == "text-copy")
                assert (stats["dit_quant"], stats["compile_mode"]) == ("int8", "none")
                assert (stats["lora_path"], stats["lora_scale"]) == ("adapters/edit.safetensors", 0.5)
                assert stats["vae_fp32_fallback"] is False
    legacy_uploader.assert_not_called()


def test_vae_task_records_stage_timings(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image

    weight = SimpleNamespace(is_cuda=True, device=torch.device("cuda:1"))
    vae = SimpleNamespace(post_quant_conv=SimpleNamespace(weight=weight))
    task = {"slug": "timed", "vae_worker": "w", "_input": tmp_path / "latents.pt", "_output_dir": tmp_path / "runs" / worker.DEFAULTS["run_name"]}
    payload = dict(seed=100, step_ms=[1.0], prefill_ms=1.0, peak_vram_bytes=None, active_attention_backend="sdpa")
    clock = Mock(side_effect=[0, 1, 10, 12, 20, 23, 30, 34])
    events = Mock()
    events.decode.return_value = Image.new("RGBA", (4, 3)), True
    wait_for_artifact = Mock(return_value=tmp_path / "latents.pt")
    load = Mock(return_value=payload)
    monkeypatch.setattr(worker, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(worker, "_wait_for_artifact", wait_for_artifact)
    monkeypatch.setattr(worker, "_decode_image", events.decode)
    monkeypatch.setattr(worker, "_publish_artifact", events.publish)
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", events.synchronize)

    loaded = worker._load_vae_item(task)
    result = worker._compute_vae(vae, worker.DEFAULTS, task, loaded, events.progress)
    events.publish.assert_not_called()
    output, fields = worker._save_image(worker.DEFAULTS, tmp_path, task, result)
    image_path = Path(output)
    stats_path = image_path.with_suffix(".json")
    assert image_path.is_file() and fields == {}

    stats = json.loads(stats_path.read_text())
    assert {key: stats[key] for key in (
        "vae_fetch_sec", "vae_decode_sec", "vae_encode_sec", "vae_upload_sec", "vae_sec", "vae_fp32_fallback",
    )} == {"vae_fetch_sec": 1, "vae_decode_sec": 2, "vae_encode_sec": 3, "vae_upload_sec": 4,
           "vae_sec": 10, "vae_fp32_fallback": True}
    load.assert_called_once_with(tmp_path / "latents.pt", map_location="cpu", weights_only=True)
    assert events.mock_calls == [
        call.progress("decoding_vae"), call.synchronize(weight.device),
        call.decode(vae, payload, worker.DEFAULTS["vae_tiling"]), call.synchronize(weight.device),
        call.publish(image_path, tmp_path, image_path.relative_to(tmp_path).as_posix()),
        call.publish(stats_path, tmp_path, stats_path.relative_to(tmp_path).as_posix()),
    ]


@pytest.mark.parametrize(("fmt", "width", "tiling", "expect_tiles"), [
    ("webp", 1056, "auto", True), ("png", 1024, "auto", False),
    ("jpg", 32, True, True), ("jpeg", 1056, False, False),
])
def test_vae_tiling_and_alpha(tmp_path, fmt, width, tiling, expect_tiles):
    torch = pytest.importorskip("torch")
    from PIL import Image

    # Return fully transparent black to distinguish alpha compositing from RGB conversion.
    vae = SimpleNamespace(config=SimpleNamespace(scale_factor_spatial=16),
                          post_quant_conv=SimpleNamespace(weight=torch.empty(0)), enable_tiling=Mock(),
                          use_tiling=True, denormalize_latents=lambda z: z,
                          decode=lambda z: -torch.ones(1, 4, 1, 32, width))
    payload = dict(latents=torch.zeros(1, 2 * width // 16, 64), height=32, width=width, seed=100,
                   step_ms=[1.0] * 8, prefill_ms=1.0, peak_vram_bytes=None, active_attention_backend="sdpa")
    torch.save(payload, tmp_path / "latents.pt")
    task = dict(_input=tmp_path / "latents.pt", _output_dir=tmp_path / "scratch", slug="tile",
                vae_worker="w", output_format=fmt)
    settings = {**worker.DEFAULTS, "vae_tiling": tiling}
    result = worker._compute_vae(vae, settings, task, worker._load_vae_item(task), lambda step: None)
    output, _ = worker._save_image(settings, tmp_path, task, result)
    if expect_tiles:
        vae.enable_tiling.assert_called_once_with(tile_sample_min_height=1152, tile_sample_min_width=1152,
                                                  tile_sample_stride_height=1024, tile_sample_stride_width=1024)
    else:
        vae.enable_tiling.assert_not_called()
        assert not vae.use_tiling
    with Image.open(output) as image:
        if fmt in ("jpeg", "jpg"):
            assert image.mode == "RGB" and image.getpixel((0, 0)) == (255, 255, 255)
        else:
            assert image.mode == "RGBA" and image.getpixel((0, 0))[3] == 0


@pytest.mark.parametrize(("width", "fp32_finite"), [(32, True), (1056, True), (1056, False)])
def test_vae_fp32_fallback(monkeypatch, width, fp32_finite):
    torch = pytest.importorskip("torch")
    from qwen21_infer import QwenImage21VAE

    vae = torch.nn.Module()
    vae.config = SimpleNamespace(scale_factor_spatial=16)
    vae.post_quant_conv = torch.nn.Conv2d(4, 4, 3, dtype=torch.float16)
    vae._channels_last = True
    vae.enable_channels_last = Mock()
    vae.enable_tiling = QwenImage21VAE.enable_tiling.__get__(vae)
    vae.enable_tiling(256, 256, 192, 192)
    vae.denormalize_latents = lambda z: z
    calls = []

    def decode(z):
        assert z.dtype == vae.post_quant_conv.weight.dtype
        tiles = (vae.tile_sample_min_width, vae.tile_sample_stride_width) if vae.use_tiling else None
        calls.append((z.dtype, tiles))
        value = 0 if z.dtype == torch.float32 and fp32_finite else float("nan")
        return torch.full((1, 4, 1, 32, width), value, dtype=z.dtype)

    vae.decode = decode
    monkeypatch.setattr(worker.gc, "collect", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    payload = dict(latents=torch.zeros(1, 2 * (width // 16), 4), height=32, width=width)
    if fp32_finite:
        image, fallback = worker._decode_image(vae, payload, False)
        assert image.size == (width, 32) and image.getpixel((0, 0)) == (128, 128, 128, 128)
        assert fallback is True
    else:
        with pytest.raises(ValueError, match="non-finite output in FP32"):
            worker._decode_image(vae, payload, False)
    assert calls == [(torch.float16, None), (torch.float32, (1024, 896) if width > 1024 else None)]
    assert vae.post_quant_conv.weight.dtype == torch.float16 and not vae.use_tiling
    assert (vae.tile_sample_min_width, vae.tile_sample_stride_width) == (256, 192)
    vae.enable_channels_last.assert_called_once_with()
    worker.gc.collect.assert_called_once_with()
    torch.cuda.empty_cache.assert_called_once_with()


def test_mocked_cross_vm_shards_and_concurrent_vae_upload(tmp_path, monkeypatch):
    class Drive(MemoryDrive):
        image_uploads = Barrier(2)

        def upload(self, path, parts):
            if parts[-1].endswith(".png"):
                assert current_thread() is not main_thread()
                self.image_uploads.wait(timeout=5)
            super().upload(path, parts)

    drive = Drive()
    root = ("ColabUltra", "project")
    drive.files[(*root, "code", "prompts.json")] = json.dumps([dict(slug=s, prompt="fog") for s in "ab"]).encode()
    drive.files[(*root, "code", "pipeline_worker.json")] = b'{"run_name":"scene", "vae_upload_workers":2}'
    monkeypatch.setenv("COLAB_ULTRA_KAGGLE", "1")
    monkeypatch.setenv("DRIVE_ACCESS_TOKEN", "test")
    monkeypatch.setenv("COLAB_ULTRA_STAGED_MODELS", str(tmp_path))
    monkeypatch.setattr(worker, "_Drive", lambda token: drive)
    monkeypatch.setattr(worker.shard_io, "drive_client", lambda: drive)
    monkeypatch.setattr(worker, "_ensure_qwen21_import_path", lambda: None)
    def save(value, path):
        assert current_thread() is not main_thread()
        path.write_text(json.dumps(value))

    def load(path, *, map_location, weights_only):
        assert current_thread() is not main_thread()
        assert map_location == "cpu" and weights_only
        return json.loads(path.read_text())

    def cpu_copy():
        assert current_thread() is main_thread()
        return [1]

    def cuda_available():
        assert current_thread() is main_thread()
        return False

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        save=save, load=load, cuda=SimpleNamespace(is_available=cuda_available)))
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=Mock()))
    monkeypatch.setitem(sys.modules, "qwen21_infer.pipeline", SimpleNamespace(calculate_dimensions=Mock()))
    tensor = SimpleNamespace(cpu=cpu_copy)
    encode = Mock(return_value=(tensor, tensor, tensor))
    pipe = Mock(return_value=(tensor, SimpleNamespace(prefill_ms=1, step_ms=[1], peak_vram_bytes=10)))
    pipe._worker_compile_cache = None
    pipe.vae.config.scale_factor_spatial = 8
    pipe.scheduler.num_inference_steps = 1
    monkeypatch.setattr(worker, "_load_embed", lambda *args: encode)
    monkeypatch.setattr(worker, "_load_dit", lambda *args: (pipe, "sdpa"))
    monkeypatch.setattr(worker, "_load_vae", lambda *args: Mock())
    monkeypatch.setattr(worker, "_decode_image", lambda *args: (
        SimpleNamespace(size=(1024, 1024), save=lambda p, **kwargs: p.write_bytes(b"image")), False))

    for role in worker.STAGE_ROLES:
        code = tmp_path / role / "project" / "code"
        code.mkdir(parents=True)
        monkeypatch.chdir(code)
        assert worker.main(["--role", role, "--worker-id", role, "--no-wait-for-upstream"]) == 0

    run = (*root, "runs", "scene")
    assert all((*run, d, "shard_00.tar") in drive.files for d in ("embeds", "latents"))
    assert not any(parts[-1].endswith(".pt") for parts in drive.files)
    for slug in "ab":
        assert drive.files[(*run, slug + ".png")] == b"image"
        stats = json.loads(drive.files[(*run, slug + ".json")])
        assert [stats[r + "_worker"] for r in worker.STAGE_ROLES] == list(worker.STAGE_ROLES)
    encode.assert_called_once()
    del drive.files[(*run, "latents", "shard_00.tar")]
    monkeypatch.chdir(tmp_path / "dit/project/code")
    assert worker.main(["--role", "dit", "--no-wait-for-upstream"]) == 0
    assert pipe.call_count == 2

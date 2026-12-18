#!/usr/bin/env python3
"""QWEN21 inference worker for Drive-backed tar shards."""

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path

STAGE_ROLES = ("embed", "dit", "vae")
ROLES = (*STAGE_ROLES, "embed_vae")
WORKER_ENV_FILE = Path("/tmp/.cu_worker_env.json")
REMOTE_SCRIPTS = Path("/content/drive/MyDrive/ColabUltra/scripts")
IMAGE_GROUP = ("qwen-image-2.1-turbo", "bf16")
INT8_CONVROT_GROUP = ("qwen-image-2.1-turbo", "int8-convrot")
INT8_CONVROT_FILENAME = "qwen_image_2.1_turbo_int8_convrot.safetensors"
COMPILE_CACHE_DIR = Path("/content/.cache/qwen21_infer")
DRIVE_CACHE_PARTS = ("ColabUltra", ".cache", "qwen21_infer")
DRIVE_COMPILE_CACHE_DIR = Path("/content/drive/MyDrive").joinpath(*DRIVE_CACHE_PARTS)
_CACHE_DIRS = {"TORCHINDUCTOR_CACHE_DIR": "inductor", "TRITON_CACHE_DIR": "triton"}
DEFAULTS = {
    "run_name": "qwen21_pipe_demo",
    "dit_batch_size": 1,
    "poll_interval_sec": 2.0,
    "drive_wait_sec": 90.0,
    "attention_backend": "auto",
    "use_flex_attention": False,
    "use_kv_cache": True,
    "compile_mode": "none",
    "dit_quant": "none",
    "lora_path": None,
    "lora_scale": 1.0,
    "embed_max_vram_gb": None,
    "vae_device": "auto",
    "vae_tiling": "auto",
    "vae_upload_workers": 3,
    "width": 1024,
    "height": 1024,
    "output_resolution": 1024,
    "output_format": "png",
    "seed_base": 100,
}
SAVE_OPTIONS = {
    "png": {"compress_level": 3},
    "jpg": {"quality": 95},
    "jpeg": {"quality": 95},
    "webp": {"lossless": True, "quality": 100, "method": 4},
}


def _read_json(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def resolve_worker(role=None, worker_id=None):
    role = role or os.environ.get("COLAB_ULTRA_WORKER_ROLE")
    worker_id = worker_id or os.environ.get("COLAB_ULTRA_WORKER_ID")
    if not role or not worker_id:
        worker_env = _read_json(WORKER_ENV_FILE)
        role = role or worker_env.get("role")
        worker_id = worker_id or worker_env.get("worker_id")
    worker_id = worker_id or os.environ.get("COLAB_ULTRA_SESSION") or socket.gethostname()
    if role not in ROLES:
        raise ValueError(f"Set a worker role from {', '.join(ROLES)}")
    if not isinstance(worker_id, str) or not worker_id.strip():
        raise ValueError("worker_id must be a nonempty string")
    return role, worker_id


def _settings(code, *, dry_run=False):
    config_path = code / "pipeline_worker.json"
    if not dry_run and not config_path.is_file() and _uses_drive_api() and (token := _drive_token()):
        _try_download_drive_file(_Drive(token), ("ColabUltra", code.parent.name, "code", config_path.name),
                                 config_path)
    cfg = _read_json(config_path)
    settings = {key: cfg.get(key, default) for key, default in DEFAULTS.items()}
    # Preserve whether the writer count was explicitly set, including zero.
    settings["save_workers"] = cfg.get("save_workers")
    if not _safe_name(settings["run_name"]):
        raise ValueError("Invalid run_name")
    settings["dit_batch_size"] = int(settings["dit_batch_size"])
    if settings["dit_batch_size"] < 1:
        raise ValueError("dit_batch_size must be positive")
    for key in ("height", "width", "output_resolution", "seed_base"):
        settings[key] = int(settings[key])
    for key in ("use_flex_attention", "use_kv_cache"):
        if not isinstance(settings[key], bool):
            raise ValueError(f"{key} must be a JSON boolean")
    if settings["attention_backend"] not in ("auto", "sdpa", "sageattention", "flash_attn"):
        raise ValueError("Unsupported attention_backend")
    if settings["compile_mode"] not in ("none", "regional", "full"):
        raise ValueError("compile_mode must be none, regional, or full")
    settings["dit_quant"] = os.environ.get("COLAB_ULTRA_DIT_QUANT", settings["dit_quant"])
    if settings["dit_quant"] not in ("none", "int8", "int8_convrot"):
        raise ValueError("dit_quant must be none, int8, or int8_convrot")
    lora_path = os.environ.get("COLAB_ULTRA_LORA_PATH", settings["lora_path"])
    if lora_path is not None and (not isinstance(lora_path, str) or not lora_path.strip()):
        raise ValueError("lora_path must be a non-empty string or null")
    settings["lora_path"] = lora_path
    lora_scale = os.environ.get("COLAB_ULTRA_LORA_SCALE", settings["lora_scale"])
    try:
        if isinstance(lora_scale, bool):
            raise ValueError
        lora_scale = float(lora_scale)
        if not math.isfinite(lora_scale):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError("lora_scale must be a finite float") from None
    settings["lora_scale"] = lora_scale
    tiling = settings["vae_tiling"]
    if not isinstance(tiling, bool) and tiling != "auto":
        raise ValueError("vae_tiling must be auto or a JSON boolean")
    upload_workers = settings["vae_upload_workers"]
    if (override := os.environ.get("COLAB_ULTRA_VAE_UPLOAD_WORKERS")) is not None:
        try:
            upload_workers = int(override)
        except ValueError:
            raise ValueError("vae_upload_workers must be a positive integer") from None
    if type(upload_workers) is not int or upload_workers < 1:
        raise ValueError("vae_upload_workers must be a positive integer")
    settings["vae_upload_workers"] = upload_workers
    cap = os.environ.get("COLAB_ULTRA_EMBED_MAX_VRAM_GB", "").strip() or settings["embed_max_vram_gb"]
    if cap is not None:
        try:
            if isinstance(cap, bool):
                raise ValueError
            cap = float(cap)
            if not math.isfinite(cap) or cap <= 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("embed_max_vram_gb must be a positive finite number") from None
    settings["embed_max_vram_gb"] = cap
    vae_device = os.environ.get("COLAB_ULTRA_VAE_DEVICE", "").strip() or _read_json(WORKER_ENV_FILE).get(
        "vae_device", settings["vae_device"],
    )
    if not isinstance(vae_device, str) or not re.fullmatch(r"auto|cpu|cuda(?::[0-9]+)?", vae_device):
        raise ValueError("vae_device must be auto, cpu, cuda, or cuda:<int>")
    settings["vae_device"] = vae_device
    for key, minimum in (("poll_interval_sec", 0.001), ("drive_wait_sec", 0.0)):
        value = float(settings[key])
        if not math.isfinite(value) or value < minimum:
            raise ValueError(f"{key} must be finite and at least {minimum}")
        settings[key] = value
    if min(settings[key] for key in ("width", "height", "output_resolution")) < 1:
        raise ValueError("Dimensions must be positive")
    settings["output_format"] = _output_format(settings["output_format"])
    return settings


def _output_format(value):
    fmt = str(value).lower().lstrip(".")
    if fmt not in SAVE_OPTIONS:
        raise ValueError(f"Unsupported output_format: {fmt!r}")
    return fmt


def _import_remote(module):
    scripts = str(REMOTE_SCRIPTS)
    if REMOTE_SCRIPTS.is_dir() and scripts not in sys.path:
        sys.path.insert(0, scripts)
    try:
        return importlib.import_module(f"cu_remote.{module}")
    except ModuleNotFoundError as exc:
        if exc.name != "cu_remote":
            raise
    source = globals().get("__file__")
    if source and Path(source).name == "qwen21_pipeline_worker.py":
        repo = str(Path(source).resolve().parents[1])
        if repo not in sys.path:
            sys.path.insert(0, repo)
    return importlib.import_module(f"colab_ultra.remote.{module}")


# The same modules are deployed as cu_remote on the VM and imported from the checkout locally.
_previous_bytecode = sys.dont_write_bytecode
try:
    sys.dont_write_bytecode = True
    shard_io = _import_remote("shards")
    shard_worker = _import_remote("shard_worker")
    pipeline = _import_remote("pipeline")
finally:
    sys.dont_write_bytecode = _previous_bytecode
DEFAULTS.update(shard_worker.DEFAULTS)
_safe_name = shard_io.safe_name
_atomic_output = shard_io.atomic_output
_publish_artifact = shard_io.publish_file
DRIVE_TOKEN_FILE = shard_io.DRIVE_TOKEN_FILE
_uses_drive_api = shard_io.uses_drive_api


def _drive_token():
    return shard_io.read_drive_token(DRIVE_TOKEN_FILE)


class _Drive(shard_io.DriveClient):
    _read_token = staticmethod(_drive_token)


def _pip_install(*packages):
    uv = shutil.which("uv")
    if uv and subprocess.run(
        [uv, "pip", "install", "--system", "--python", sys.executable, "-q", *packages]
    ).returncode == 0:
        importlib.invalidate_caches()
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    importlib.invalidate_caches()


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _model_scope(role, dit_quant="none"):
    if role == "dit" and dit_quant == "int8_convrot":
        return ("model_index.json", "scheduler/*", "transformer/config.json", "vae/*")
    directories = {
        "embed": ("processor", "text_encoder"),
        "dit": ("scheduler", "transformer", "vae"),
        "vae": ("vae",),
        "embed_vae": ("processor", "text_encoder", "vae"),
    }
    return ("model_index.json", *(f"{directory}/*" for directory in directories[role]))


def _stage_models(scope, dit_quant="none"):
    models = _import_remote("models")
    variant = models.variant_dir(*IMAGE_GROUP)
    if not (variant / "manifest.json").is_file() and _uses_drive_api() and (token := _drive_token()):
        _try_download_drive_file(_Drive(token), ("ColabUltra", "models", *IMAGE_GROUP, "manifest.json"),
                                 variant / "manifest.json")
    entries = models.read_manifest(variant)["files"]
    files = {}
    for pattern in scope:
        names = [name for name in entries if fnmatchcase(name, pattern)]
        if not names:
            raise ValueError(f"Missing {pattern} in {variant}/manifest.json")
        for name in names:
            files[name] = entries[name].get("source") or f"hf://Qwen/Qwen-Image-2.1-Turbo/{name}"
    content_free = shutil.disk_usage("/content").free if Path("/content").exists() else 0
    tmp_free = shutil.disk_usage("/tmp").free
    root = Path("/content/models") if content_free >= min(35 * 1024**3, tmp_free) else Path("/tmp/models")
    # cu_remote.models reads Kaggle's token from DRIVE_ACCESS_TOKEN.
    token = _drive_token()
    inject_token = os.environ.get("COLAB_ULTRA_KAGGLE") == "1" and token and "DRIVE_ACCESS_TOKEN" not in os.environ
    if inject_token:
        os.environ["DRIVE_ACCESS_TOKEN"] = token
    try:
        models.ensure(*IMAGE_GROUP, files, to=root.joinpath(*IMAGE_GROUP))
        if dit_quant == "int8_convrot":
            source = f"hf://Comfy-Org/Qwen-Image-2.1/diffusion_models/{INT8_CONVROT_FILENAME}"
            models.ensure(*INT8_CONVROT_GROUP, {INT8_CONVROT_FILENAME: source}, to=root.joinpath(*INT8_CONVROT_GROUP))
    finally:
        if inject_token:
            del os.environ["DRIVE_ACCESS_TOKEN"]
    return root


def _nonempty_file(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except FileNotFoundError:
        return False


def wait_for_drive_file(path: Path, timeout_sec: float = 90.0, poll_sec: float = 1.0, *, pull=None) -> Path:
    deadline = time.monotonic() + timeout_sec
    while True:
        # Listing the directory refreshes Drive FUSE's cached entries.
        try:
            os.listdir(path.parent)
        except OSError:
            pass
        if _nonempty_file(path):
            return path
        remaining = deadline - time.monotonic()
        if pull is not None and remaining > 0:
            pull(deadline)
            if _nonempty_file(path):
                return path
            remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FileNotFoundError(f"Drive file missing or empty after {timeout_sec:g}s: {path}")
        time.sleep(min(poll_sec, remaining))


def _wait_for_artifact(project_root, relative, timeout_sec):
    _import_remote("models").check_relative(relative)
    return shard_io.ensure_local(project_root / relative, ("ColabUltra", project_root.name, *Path(relative).parts),
                                 timeout_sec=timeout_sec)


def _try_download_drive_file(drive, parts, dest, *, deadline=None):
    try:
        parent = drive.folder(parts[:-1], deadline=deadline)
        entry = drive.find(parent, parts[-1], deadline=deadline) if parent else None
        if not entry or int(entry.get("size", 0)) <= 0:
            return False
        with _atomic_output(dest) as staged:
            drive.download(entry, staged, deadline=deadline)
    except (OSError, ValueError, KeyError):
        # Drive may have listed the name before its media became available.
        return False
    return True


def _edit_image_specs(task):
    specs = task.get("edit_image")
    if specs is None or specs == "":
        return []
    if isinstance(specs, str):
        return [specs]
    if not isinstance(specs, list) or any(not isinstance(spec, str) or not spec for spec in specs):
        raise ValueError("edit_image must be a path or a list of paths")
    return specs


def _ensure_qwen21_import_path():
    """Use the bundled libraries locally or the synced copies on a remote worker."""
    source = globals().get("__file__")
    if source and Path(source).name == "qwen21_pipeline_worker.py":
        engines_root = Path(source).resolve().parents[1] / "engines"
        if (engines_root / "qwen21_infer").is_dir() and str(engines_root) not in sys.path:
            sys.path.insert(0, str(engines_root))
    if REMOTE_SCRIPTS.is_dir() and str(REMOTE_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(REMOTE_SCRIPTS))

    for name in ("shared_ops", "qwen21_infer"):
        try:
            importlib.import_module(name)
            continue
        except ModuleNotFoundError as exc:
            if exc.name != name or not (token := _drive_token()):
                raise
        _download_inference_library(name, _Drive(token))
        if str(REMOTE_SCRIPTS) not in sys.path:
            sys.path.insert(0, str(REMOTE_SCRIPTS))
        importlib.invalidate_caches()


def _download_inference_library(name, drive):
    destination = REMOTE_SCRIPTS / name
    try:
        parent = drive.folder(("ColabUltra", "scripts", name))
        if parent is None:
            raise FileNotFoundError(name)
        REMOTE_SCRIPTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=REMOTE_SCRIPTS) as temp:
            package = Path(temp) / name
            drive.download_python_tree(parent, package)
            if not _nonempty_file(package / "__init__.py"):
                raise FileNotFoundError(f"{name}/__init__.py")
            try:
                package.replace(destination)
            except OSError:
                if not _nonempty_file(destination / "__init__.py"):
                    raise
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Could not load the Drive {name} library ({type(exc).__name__}). "
                           f"Run colab-ultra sync-remote with {name} available.") from None


def _wait_for_edit_image(spec, code, project_root, timeout_sec):
    resolve_image = _import_remote("recipe").resolve_image
    deadline = time.monotonic() + timeout_sec
    spec_path = Path(spec).expanduser()
    while True:
        try:
            path = resolve_image(spec, code, project_root)
            break
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise
            if (spec_path.parts and not spec_path.is_absolute() and ".." not in spec_path.parts
                    and _uses_drive_api() and (token := _drive_token())):
                drive = _Drive(token)
                project_parts = ("ColabUltra", project_root.name)
                parents = ((*project_parts, "code"), project_parts, (*project_parts, "data"), (*project_parts, "runs"))
                if any(_try_download_drive_file(drive, (*parent, *spec_path.parts), code / spec_path, deadline=deadline)
                       for parent in parents):
                    continue
            # Refresh the candidate directories before retrying recipe resolution.
            for folder in (code, project_root, project_root / "data", project_root / "runs"):
                try:
                    os.listdir((folder / spec_path).parent)
                except OSError:
                    pass
            time.sleep(max(0.0, min(1.0, deadline - time.monotonic())))
    return wait_for_drive_file(path, timeout_sec=max(0.0, deadline - time.monotonic()))


def _device_dtype(device):
    import torch

    if device.type == "cpu":
        return torch.float32
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def _load_embed(settings, bf16_dir):
    import torch
    from packaging.version import Version

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cap = settings["embed_max_vram_gb"]
    if device.type == "cuda" and cap is None and torch.cuda.get_device_properties(0).total_memory <= 16.5 * 1024**3:
        cap = 12
    offload = device.type == "cuda" and cap is not None
    packages = []
    if Version(_package_version("transformers") or "0") < Version("4.57"):
        packages.append("transformers>=4.57")
    if offload and not _package_version("accelerate"):
        packages.append("accelerate")
    if packages:
        _pip_install(*packages)

    from qwen21_infer.runtime.text_encoder import Qwen3VLPromptEncoder

    placement = {}
    if offload:
        from psutil import virtual_memory

        placement = {"device_map": "auto", "max_memory": {0: f"{cap:g}GiB", "cpu": virtual_memory().available}}
    return Qwen3VLPromptEncoder(bf16_dir, device=device, dtype=_device_dtype(device), **placement)


def _save_payload(dest, payload):
    import torch

    with _atomic_output(dest) as staged:
        torch.save(payload, staged)


def _edit_paths(task, settings, code):
    return [_wait_for_edit_image(spec, code, code.parent, settings["drive_wait_sec"])
            for spec in _edit_image_specs(task)]


def _load_embed_item(settings, code, calculate_dimensions, task):
    from PIL import Image

    prompt = task["prompt"]
    if not isinstance(prompt, str):
        raise ValueError("prompt must be a string")
    resolution = int(task.get("output_resolution", settings["output_resolution"]))
    if resolution < 1:
        raise ValueError("output_resolution must be positive")
    paths = _edit_paths(task, settings, code)
    digests = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(partial(source.read, 1024 * 1024), b""):
                digest.update(chunk)
        digests.append(digest.hexdigest())
    key = json.dumps([prompt, resolution, digests], ensure_ascii=False).encode()
    digest = hashlib.sha256(key).hexdigest()
    dest = task["_output_dir"] / ("embed-" + digest + ".pt")
    images = []
    for path in paths:
        with Image.open(path) as image:
            size = calculate_dimensions(resolution**2, image.width / image.height)
            images.append(image.convert("RGBA").resize(size, Image.Resampling.LANCZOS))
    return dest, (prompt, resolution, images)


def _encode_embed(encoder, prompt, resolution, images):
    embeds, mask, slots = encoder(prompt, condition_images=images or None)
    return {
        "prompt": prompt, "prompt_embeds": embeds.cpu(), "prompt_embeds_mask": mask.cpu(),
        "image_pad_mask": slots.cpu(), "output_resolution": resolution, "edit_sizes": [im.size for im in images],
    }


def _restore_compile_cache(archive):
    restored = 0
    try:
        with tempfile.TemporaryDirectory() as staging:
            source = archive
            if _uses_drive_api():
                source = Path(staging) / archive.name
                if not _try_download_drive_file(_Drive(_drive_token()), (*DRIVE_CACHE_PARTS, archive.name), source):
                    return 0
            if not _nonempty_file(source):
                return 0
            with tarfile.open(source, "r:") as tar:
                for entry in tar:
                    path = Path(entry.name)
                    if (path.is_absolute() or ".." in path.parts or not path.parts
                            or path.parts[0] not in _CACHE_DIRS.values()
                            or not (entry.isdir() or (entry.isfile() and len(path.parts) > 1))):
                        raise tarfile.ExtractError("Invalid compile cache entry")
                    target = COMPILE_CACHE_DIR / path
                    if target.resolve() != COMPILE_CACHE_DIR.resolve() / path:
                        raise tarfile.ExtractError("Compile cache path contains a symlink")
                    if entry.isfile():
                        with _atomic_output(target) as staged, tar.extractfile(entry) as src:
                            with staged.open("wb") as dest:
                                shutil.copyfileobj(src, dest)
                            staged.chmod(0o600 | (entry.mode & 0o100))
                        restored += 1
    except (OSError, tarfile.TarError, EOFError, ValueError) as exc:
        print(f"[Cache] Restore failed for {archive.name} ({type(exc).__name__})", flush=True)
        return 0
    return restored


def _save_compile_cache(archive, restored):
    try:
        files = [path for name in _CACHE_DIRS.values() for path in (COMPILE_CACHE_DIR / name).rglob("*")
                 if path.is_file() and path.resolve() == COMPILE_CACHE_DIR.resolve() / path.relative_to(COMPILE_CACHE_DIR)]
        if len(files) <= restored:
            return
        with tempfile.TemporaryDirectory() as staging:
            source = Path(staging) / archive.name
            with tarfile.open(source, "w", dereference=True) as tar:
                for path in files:
                    tar.add(path, arcname=path.relative_to(COMPILE_CACHE_DIR), recursive=False)
            if _uses_drive_api():
                _Drive(_drive_token()).upload(source, (*DRIVE_CACHE_PARTS, archive.name))
            else:
                with _atomic_output(archive) as dest:
                    shutil.copyfile(source, dest)
    except (OSError, tarfile.TarError) as exc:
        print(f"[Cache] Save failed for {archive.name} ({type(exc).__name__})", flush=True)


def _configure_compile_cache(torch, device):
    for var, name in _CACHE_DIRS.items():
        directory = COMPILE_CACHE_DIR / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(directory)
    if _uses_drive_api():
        if not _drive_token():
            return None
    elif not DRIVE_COMPILE_CACHE_DIR.parent.parent.is_dir():
        return None
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm{major}{minor}"
    else:
        arch = f"cpu_{platform.machine()}"
    tag = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{arch}_pt{torch.__version__}_tr{_package_version('triton') or 'unknown'}")
    archive = DRIVE_COMPILE_CACHE_DIR / f"{tag}.tar"
    return archive, _restore_compile_cache(archive)


def _load_dit(settings, bf16_dir, code=None):
    import torch
    from qwen21_infer import QwenImage21TurboPipeline
    from qwen21_infer.ops.attention import _available

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = settings["attention_backend"]
    if (backend in ("auto", "sageattention") and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8 and importlib.util.find_spec("sageattention") is None):
        install = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sageattention==1.0.6"])
        if install.returncode:
            print(f"[Dependencies] SageAttention install failed (exit {install.returncode})", flush=True)
        importlib.invalidate_caches()
    cache = _configure_compile_cache(torch, device) if settings["compile_mode"] != "none" else None
    dit_checkpoint = None
    if settings["dit_quant"] == "int8_convrot":
        dit_checkpoint = bf16_dir.with_name(INT8_CONVROT_GROUP[1]) / INT8_CONVROT_FILENAME
    lora_path = settings["lora_path"]
    if lora_path is not None:
        lora_path = Path(lora_path).expanduser()
        timeout = settings["drive_wait_sec"]
        if lora_path.is_absolute():
            lora_path = wait_for_drive_file(lora_path, timeout_sec=timeout)
        else:
            project_root = code.parent if code is not None else Path.cwd()
            lora_path = _wait_for_artifact(project_root, lora_path.as_posix(), timeout)
    pipe = QwenImage21TurboPipeline.from_pretrained(
        bf16_dir, device=device, dtype=_device_dtype(device), attention_backend=backend,
        use_flex_attention=settings["use_flex_attention"], compile_mode=settings["compile_mode"],
        load_text_encoder=False, quantization=settings["dit_quant"], dit_checkpoint=dit_checkpoint,
        lora_path=lora_path, lora_scale=settings["lora_scale"],
    )
    if pipe.scheduler.num_inference_steps != 8:
        raise ValueError("Qwen-Image-2.1-Turbo requires an eight-step model index")
    pipe._worker_compile_cache = cache
    if not settings["use_kv_cache"] or not pipe.dit.config.causal_condition:
        return pipe, "flex_attention" if settings["use_flex_attention"] else "sdpa"
    active = "sdpa"
    if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
            and pipe.dit.config.attention_head_dim in (64, 128)):
        for extension in ("sageattention", "flash_attn"):
            if backend in ("auto", extension) and _available(extension):
                active = extension
                break
    return pipe, active


def _load_dit_item(settings, code, task):
    import torch
    from PIL import Image

    path = task["_input"]
    embeds = torch.load(path, map_location="cpu", weights_only=True)
    images = []
    for path in _edit_paths(task, settings, code):
        with Image.open(path) as image:
            images.append(image.convert("RGBA"))
    return embeds, images


def _compute_dit(pipe, active, settings, task, loaded, progress):
    start = time.perf_counter()
    embeds, images = loaded
    # The pipeline rounds the requested canvas down to an even latent grid.
    grid = 2 * pipe.vae.config.scale_factor_spatial
    height, width = (int(task.get(key, settings[key])) // grid * grid for key in ("height", "width"))
    seed = int(task.get("seed", settings["seed_base"]))
    steps = pipe.scheduler.num_inference_steps

    def report_step(i, _latents, _velocity):
        progress(f"dit_step_{i + 1}/{steps}")

    latents, stats = pipe(
        prompt_embeds=embeds["prompt_embeds"], prompt_embeds_mask=embeds["prompt_embeds_mask"],
        image_pad_mask=embeds["image_pad_mask"], condition_images=images, output_resolution=embeds["output_resolution"],
        height=height, width=width, seed=seed, use_kv_cache=settings["use_kv_cache"],
        output_type="latent", return_stats=True, step_callback=report_step,
    )
    metadata = {"prefill_ms": stats.prefill_ms, "step_ms": list(stats.step_ms),
                "peak_vram_bytes": stats.peak_vram_bytes, "active_attention_backend": active,
                "dit_quant": settings["dit_quant"], "compile_mode": settings["compile_mode"]}
    if settings["lora_path"] is not None:
        metadata.update(lora_path=settings["lora_path"], lora_scale=settings["lora_scale"])
    payload = {"latents": latents.cpu(), "height": height, "width": width, "seed": seed, **metadata}
    return payload, {"dit_sec": time.perf_counter() - start, **metadata}


def _save_latents(task, result):
    payload, fields = result
    dest = task["_output_dir"] / (task["slug"] + ".pt")
    _save_payload(dest, payload)
    return dest, fields


def _load_vae(bf16_dir, settings):
    import torch
    from qwen21_infer import QwenImage21VAE, QwenImage21VAEConfig
    from qwen21_infer.pipeline import _checkpoint
    from qwen21_infer.runtime.loader import load_safetensors

    requested = settings["vae_device"]
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    vae_dir = bf16_dir / "vae"
    with torch.device("meta"):
        vae = QwenImage21VAE(QwenImage21VAEConfig.from_json(vae_dir / "config.json")).eval()
    load_safetensors(vae, _checkpoint(vae_dir), device=device, dtype_override=_device_dtype(device))
    if device.type == "cuda":
        vae.enable_channels_last()
    return vae


def _decode_image(vae, payload, tiling):
    import torch
    from PIL import Image

    height, width = payload["height"], payload["width"]
    scale = vae.config.scale_factor_spatial
    if tiling is True or (tiling == "auto" and max(height, width) > 1024):
        vae.enable_tiling(tile_sample_min_height=1152, tile_sample_min_width=1152,
                          tile_sample_stride_height=1024, tile_sample_stride_width=1024)
    else:
        vae.use_tiling = False
    with torch.inference_mode():
        latents = payload["latents"]
        batch, _, channels = latents.shape
        z = latents.transpose(1, 2).reshape(batch, channels, 1, height // scale, width // scale)
        z = z.to(vae.post_quant_conv.weight)
        rgba = vae.decode(vae.denormalize_latents(z))
        fp32_fallback = z.dtype == torch.float16 and not torch.isfinite(rgba).all().item()
        if fp32_fallback:
            print("[VAE warning] Non-finite FP16 output. Retrying decode in FP32.", file=sys.stderr, flush=True)
            del rgba
            was_tiled = vae.use_tiling
            large_image = max(height, width) > 1024
            if large_image:
                tile_config = (vae.tile_sample_min_height, vae.tile_sample_min_width,
                               vae.tile_sample_stride_height, vae.tile_sample_stride_width)
            try:
                vae.to(torch.float32)
                if large_image:
                    vae.enable_tiling(1024, 1024, 896, 896)
                rgba = vae.decode(vae.denormalize_latents(z.float()))
                if not torch.isfinite(rgba).all().item():
                    raise ValueError("VAE decode produced non-finite output in FP32")
            finally:
                try:
                    vae.to(torch.float16)
                    if vae._channels_last:
                        vae.enable_channels_last()
                    if large_image:
                        vae.enable_tiling(*tile_config)
                    vae.use_tiling = was_tiled
                finally:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        rgba = rgba[0, :, 0]
        pixels = (rgba.float() * 0.5 + 0.5).clamp(0, 1).mul(255).round().to(torch.uint8)
        return Image.fromarray(pixels.permute(1, 2, 0).contiguous().cpu().numpy()), fp32_fallback


def _load_vae_item(task):
    import torch

    t_fetch = time.perf_counter()
    path = task["_input"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    vae_fetch_sec = time.perf_counter() - t_fetch

    return payload, vae_fetch_sec


def _compute_vae(vae, settings, task, loaded, progress):
    import torch

    payload, vae_fetch_sec = loaded
    progress("decoding_vae")
    weight = vae.post_quant_conv.weight
    cuda_device = weight.device if torch.cuda.is_available() and weight.is_cuda else None
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
    t_decode = time.perf_counter()
    image, fp32_fallback = _decode_image(vae, payload, settings["vae_tiling"])
    if cuda_device is not None:
        torch.cuda.synchronize(cuda_device)
    vae_decode_sec = time.perf_counter() - t_decode

    metadata = {k: v for k, v in payload.items() if k != "latents"}
    return image, fp32_fallback, vae_fetch_sec, vae_decode_sec, metadata


def _save_image(settings, project_root, task, result):
    from PIL import Image

    image, fp32_fallback, vae_fetch_sec, vae_decode_sec, payload = result
    slug = task["slug"]
    fmt = _output_format(task.get("output_format", settings["output_format"]))
    run_dir = task["_output_dir"]
    out_path = run_dir / f"{slug}.{fmt}"
    with _atomic_output(out_path) as staged:
        t_encode = time.perf_counter()
        if fmt in ("jpg", "jpeg"):
            white = Image.new("RGB", image.size, "white")
            white.paste(image, mask=image.getchannel("A"))
            image = white
        image.save(staged, format="JPEG" if fmt in ("jpg", "jpeg") else fmt.upper(), **SAVE_OPTIONS[fmt])
        vae_encode_sec = time.perf_counter() - t_encode
    stats = {
        "slug": slug, "file": out_path.name, "vae_worker": task["vae_worker"],
        "output_size": list(image.size), "vae_fp32_fallback": fp32_fallback,
        "vae_fetch_sec": vae_fetch_sec, "vae_decode_sec": vae_decode_sec, "vae_encode_sec": vae_encode_sec,
        **{key: task[key] for key in ("embed_worker", "embed_sec", "embed_cache_hit", "dit_worker", "dit_sec")
           if key in task},
        **{key: payload[key] for key in ("seed", "prefill_ms", "step_ms", "peak_vram_bytes", "active_attention_backend")},
        **{key: payload[key] for key in ("dit_quant", "compile_mode", "lora_path", "lora_scale") if key in payload},
    }
    stats_path = run_dir / f"{slug}.json"

    t_up = time.perf_counter()
    _publish_artifact(out_path, project_root, f"runs/{settings['run_name']}/{out_path.name}")
    vae_upload_sec = time.perf_counter() - t_up
    stats["vae_upload_sec"] = vae_upload_sec
    stats["vae_sec"] = vae_fetch_sec + vae_decode_sec + vae_encode_sec + vae_upload_sec
    with _atomic_output(stats_path) as staged:
        staged.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if slug.casefold() != "manifest":
        _publish_artifact(stats_path, project_root, f"runs/{settings['run_name']}/{stats_path.name}")

    return str(out_path), {}


def _worker_script_path(code):
    name = "qwen21_pipeline_worker.py"
    source = globals().get("__file__")
    if source and Path(source).name == name and Path(source).is_file():
        return Path(source).resolve()
    for directory in (code, REMOTE_SCRIPTS, Path.cwd()):
        path = directory / name
        if path.is_file():
            return path.resolve()
    raise RuntimeError(f"Place {name} in {code} or {REMOTE_SCRIPTS} to launch embed_vae children.")


def _launch_embed_vae(script, code, worker_id, model_root, settings):
    import torch

    if os.environ.get("COLAB_ULTRA_KAGGLE") == "1":
        _ensure_qwen21_import_path()

    env = {**os.environ, "COLAB_ULTRA_STAGED_MODELS": str(model_root)}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(code), env.get("PYTHONPATH"))))
    token = _drive_token()
    if token:
        env["COLAB_ULTRA_DRIVE_TOKEN"] = token
    visible_devices = env.get("CUDA_VISIBLE_DEVICES")
    all_devices = visible_devices is not None and visible_devices.strip().lower() == "all"
    if all_devices:
        # CUDA expects an unset mask to expose all GPUs.
        env.pop("CUDA_VISIBLE_DEVICES")
        os.environ.pop("CUDA_VISIBLE_DEVICES")
    try:
        gpu_count = torch.cuda.device_count()
    finally:
        if all_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
    children = []

    def launch(role, suffix, child_env):
        child = subprocess.Popen(
            [sys.executable, "-u", str(script), *shard_worker.child_arguments(settings), "--order",
             "reverse" if suffix == "vae-1" else "forward" if role == "vae" else settings["shard_order"], "--role", role, "--worker-id", f"{worker_id}-{suffix}"],
            env=child_env,
        )
        children.append(child)
        return child

    try:
        if gpu_count >= 2:
            devices = env.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
            gpu0, gpu1 = devices[0].strip(), devices[1].strip()
            embed_env = {**env, "CUDA_VISIBLE_DEVICES": gpu0, "COLAB_ULTRA_EMBED_MAX_VRAM_GB": "12"}
            vae0_env = {**env, "CUDA_VISIBLE_DEVICES": gpu0, "COLAB_ULTRA_VAE_DEVICE": "cuda"}
            vae1_env = {**env, "CUDA_VISIBLE_DEVICES": gpu1, "COLAB_ULTRA_VAE_DEVICE": "cuda"}
            embed_proc = launch("embed", "embed", embed_env)
            launch("vae", "vae-1", vae1_env)
            vae0_launched = False
        else:
            embed_proc = launch("embed", "embed", env)
            status = embed_proc.wait()
            children.remove(embed_proc)
            if status != 0:
                return status if status > 0 else 1
            launch("vae", "vae", env)
            vae0_launched = True

        while children:
            for child in children[:]:
                status = child.poll()
                if status is not None:
                    children.remove(child)
                    if status != 0:
                        return status if status > 0 else 1
                    if child is embed_proc and not vae0_launched:
                        launch("vae", "vae-0", vae0_env)
                        vae0_launched = True
            if children:
                time.sleep(0.25)
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one stage of the Qwen-Image-2.1-Turbo pipeline")
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--worker-id")
    parser.add_argument("--dry-run", action="store_true", help="Show shard and model settings")
    shard_worker.add_arguments(parser)
    args = parser.parse_args(argv)
    cwd = Path.cwd()
    code = cwd if cwd.name == "code" else cwd / "code"
    try:
        role, worker_id = resolve_worker(args.role, args.worker_id)
        dry_run = args.dry_run or os.environ.get("CU_DRY_RUN") == "1"
        settings = _settings(code, dry_run=dry_run)
        shard_worker.configure(settings, args, role)
        if not _safe_name(worker_id):
            raise ValueError("Invalid worker_id")
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    dit_quant = settings["dit_quant"] if role == "dit" else "none"
    scope = _model_scope(role, dit_quant)
    if dry_run:
        print(f"Dry run: role={role} worker_id={worker_id} run_name={settings['run_name']}")
        print(f"Model staging: {'/'.join(IMAGE_GROUP)}: {', '.join(scope)}")
        if dit_quant == "int8_convrot":
            print(f"Model staging: {'/'.join(INT8_CONVROT_GROUP)}: {INT8_CONVROT_FILENAME}")
        print(f"Settings: {json.dumps(settings, sort_keys=True)}")
        if role == "embed_vae":
            print("On 2+ GPUs, embed uses GPU 0 (12GiB cap) alongside vae on GPU 1. GPU 0 joins vae after embed exits.")
        return 0

    try:
        if role == "embed_vae":
            script = _worker_script_path(code)
            return _launch_embed_vae(script, code, worker_id, _stage_models(scope), settings)
        staged_models = os.environ.get("COLAB_ULTRA_STAGED_MODELS")
        nvme_root = Path(staged_models) if staged_models else _stage_models(scope, dit_quant)
        bf16_dir = nvme_root.joinpath(*IMAGE_GROUP)
        _ensure_qwen21_import_path()
        if role == "embed":
            from qwen21_infer.pipeline import calculate_dimensions

            process = shard_worker.EmbeddingStage(partial(_load_embed_item, settings, code, calculate_dimensions),
                                                  partial(_encode_embed, _load_embed(settings, bf16_dir)), _save_payload)
        elif role == "dit":
            pipe, active = _load_dit(settings, bf16_dir, code)
            process = pipeline.FunctionStage(load=partial(_load_dit_item, settings, code),
                                             compute=partial(_compute_dit, pipe, active, settings), save=_save_latents)
            try:
                return shard_worker.run_stage(role, worker_id, settings, code, process)
            finally:
                if pipe._worker_compile_cache is not None:
                    _save_compile_cache(*pipe._worker_compile_cache)
        else:
            process = pipeline.FunctionStage(load=_load_vae_item,
                                             compute=partial(_compute_vae, _load_vae(bf16_dir, settings), settings),
                                             save=partial(_save_image, settings, code.parent))
        return shard_worker.run_stage(role, worker_id, settings, code, process)
    except Exception as exc:
        raise SystemExit(f"Qwen21 {role} worker failed ({type(exc).__name__}): {exc}") from None


if __name__ == "__main__":
    # Colab evaluates this source in a kernel whose argv belongs to IPython.
    argv = sys.argv[1:] if Path(sys.argv[0]).name == "qwen21_pipeline_worker.py" else []
    result = main(argv)
    if result:
        raise SystemExit(result)

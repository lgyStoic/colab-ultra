#!/usr/bin/env python3
"""Drive shard worker for SeedVR2 image upscaling.

Each prompts.json item supplies a slug and an input_image (project-relative path,
e.g. data/photo.jpg). Optional scale and seed override pipeline_worker.json.
Tile sizes and overlap are in output pixels, both multiples of 16.
"""
import argparse
import gc
from functools import partial
from importlib import import_module, util
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

SCRIPTS = Path("/content/drive/MyDrive/ColabUltra/scripts")
SCRIPT = "seedvr2_pipeline_worker.py"
source = Path(globals().get("__file__", SCRIPT)).resolve()
if source.name == SCRIPT and (source.parents[1] / "engines").is_dir():
    sys.path[:0] = [str(source.parents[1]), str(source.parents[1] / "engines")]
if SCRIPTS.is_dir():
    sys.path.insert(0, str(SCRIPTS))
try:
    from cu_remote import models, pipeline, recipe, shard_worker, shards
except ModuleNotFoundError as exc:
    if exc.name != "cu_remote":
        raise
    from colab_ultra.remote import models, pipeline, recipe, shard_worker, shards

DRIVE_TOKEN_FILE = shards.DRIVE_TOKEN_FILE
DIT_FILE = "seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors"
VAE_FILE = "ema_vae_fp16.safetensors"
WEIGHTS = {"dit": ("fp8-mixed", DIT_FILE, "AInVFX/SeedVR2_comfyUI"),
           "vae": ("fp8-mixed", VAE_FILE, "numz/SeedVR2_comfyUI")}
ROLES = ("embed", "dit", "vae", "embed_vae", "all")
DEFAULTS = dict(shard_worker.DEFAULTS, run_name="seedvr2", output_format="png", scale=2,
                seed_base=0, tile_size=768, overlap=64, grading_strength=0.0,
                quant_mode="int8_convrot", attention_backend="auto", compile_mode="none",
                cache_dir="/content/.cache/seedvr2_infer", dit_path=None, vae_path=None,
                lora_path=None, lora_scale=1.0, vae_fp32_fallback=True,
                dit_batch_size=1, quant_txt=True)


def _drive_token():
    return shards.read_drive_token(DRIVE_TOKEN_FILE)


def _json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _settings(code, args, role):
    path = code / "pipeline_worker.json"
    if not path.exists() and not args.dry_run and shards.uses_drive_api() and _drive_token():
        try:
            shards.ensure_local(path, ("ColabUltra", code.parent.name, "code", path.name))
        except FileNotFoundError:
            pass
    cfg = {**DEFAULTS, **_json(path)}
    cfg.update({key: v for key, v in vars(args).items() if key in cfg and v is not None})
    if args.dit_batch_size is None and os.getenv("COLAB_ULTRA_DIT_BATCH_SIZE") is not None:
        cfg["dit_batch_size"] = int(os.environ["COLAB_ULTRA_DIT_BATCH_SIZE"])
    if not shards.safe_name(cfg["run_name"]):
        raise ValueError("Unsafe run_name")
    if type(cfg["dit_batch_size"]) is not int or cfg["dit_batch_size"] < 1:
        raise ValueError("dit_batch_size must be a positive integer")
    size, overlap = cfg["tile_size"], cfg["overlap"]
    if not (0 <= overlap < size) or size % 16 or overlap % 16:
        raise ValueError("tile_size and overlap must be multiples of 16 with 0 <= overlap < tile_size")
    shard_worker.configure(cfg, args, role)
    return cfg


def _checkpoint(kind, cfg, code):
    if cfg[kind + "_path"]:
        path = code / Path(cfg[kind + "_path"]).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    variant, name, repo = WEIGHTS[kind]
    # models.ensure expects the token in DRIVE_ACCESS_TOKEN on Kaggle.
    previous = os.environ.get("DRIVE_ACCESS_TOKEN")
    token = _drive_token()
    if token:
        os.environ["DRIVE_ACCESS_TOKEN"] = token
    try:
        files = models.ensure("seedvr2-7b-sharp", variant, {name: f"hf://{repo}/{name}"},
                              to=Path("/tmp/models/seedvr2-7b-sharp") / variant)
    finally:
        if previous is None:
            os.environ.pop("DRIVE_ACCESS_TOKEN", None)
        else:
            os.environ["DRIVE_ACCESS_TOKEN"] = previous
    return files[name]


def _runtime_dependencies():
    packages = {"omegaconf": "omegaconf>=2.3", "rotary_embedding_torch": "rotary_embedding_torch>=0.5.3",
                "diffusers": "diffusers>=0.33.1", "einops": "einops", "safetensors": "safetensors",
                "psutil": "psutil"}
    missing = [pkg for name, pkg in packages.items() if util.find_spec(name) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)


def _ensure_sageattention(device, backend):
    import torch

    if (backend in ("auto", "sageattention") and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8 and util.find_spec("sageattention") is None):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sageattention==1.0.6"], check=False)


def _load_engine(role, cfg, code):
    import torch
    from seedvr2_infer import SeedVR2Config, SeedVR2DiT, SeedVR2VAE
    from seedvr2_infer.runtime.compile import configure_compile_cache

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8 else torch.bfloat16
    keep_patterns = list(cfg.get("keep_bf16_patterns", ("blocks.35",)))
    if not cfg.get("quant_txt", True):
        for pat in ("*.txt", "*.txt.*"):
            if pat not in keep_patterns:
                keep_patterns.append(pat)
    config = SeedVR2Config(quant_mode=cfg["quant_mode"], compute_dtype=dtype,
                           vae_dtype=torch.float16 if device.type == "cuda" else torch.float32,
                           attention_backend=cfg["attention_backend"], compile_mode=cfg["compile_mode"],
                           keep_bf16_patterns=tuple(keep_patterns),
                           group_size=cfg.get("group_size", 256), vae_fp32_fallback=cfg["vae_fp32_fallback"],
                           lora_path=code / cfg["lora_path"] if cfg["lora_path"] else None, lora_scale=cfg["lora_scale"])
    if role == "dit":
        if config.compile_mode != "none":
            configure_compile_cache(cfg["cache_dir"])
        _ensure_sageattention(device, cfg["attention_backend"])
        return SeedVR2DiT.from_checkpoint(_checkpoint("dit", cfg, code), config, device=device)
    return SeedVR2VAE.from_checkpoint(_checkpoint("vae", cfg, code), config, device=device)


def _image_path(task, code):
    spec = task.get("input_image") or task.get("image") or task.get("edit_image")
    if not isinstance(spec, str) or not spec:
        raise ValueError("Expected an input_image path")
    try:
        return recipe.resolve_image(spec, code, code.parent)
    except FileNotFoundError:
        if not shards.uses_drive_api():
            raise
        models.check_relative(spec)
    root = code.parent
    for folder in (code, root, root / "data", root / "runs"):
        path = folder / spec
        try:
            return shards.ensure_local(path, ("ColabUltra", root.name, *path.relative_to(root).parts))
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"Missing input_image {spec!r} in project {root.name}")


def _load_image(code, cfg, task):
    from PIL import Image
    import numpy as np
    import torch

    scale = float(task.get("scale", cfg["scale"]))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a positive image scale")
    with Image.open(_image_path(task, code)) as im:
        size = tuple(max(1, round(n * scale)) for n in im.size)
        resized = im.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).unsqueeze(0)
    return pixels.float().div_(127.5).sub_(1)


def _load_payload(task):
    import torch

    return torch.load(task["_input"], map_location="cpu", weights_only=True)


def _grid(tiling, cfg, h, w):
    return tiling.GridSpec(h, w, cfg["tile_size"] // 8, cfg["overlap"] // 8)


def _embed(vae, tiling, cfg, task, image, progress):
    from torch.nn import functional as F

    progress("encode")
    h, w = image.shape[-2:]
    padded = F.pad(image, (0, -w % 16, 0, -h % 16), value=-1)
    grid = _grid(tiling, cfg, padded.size(-2) // 8, padded.size(-1) // 8)
    tiles = (vae.encode(tile).cpu() for tile in tiling.extract_tiles(padded, grid.scaled(8)))
    return dict(latent=tiling.blend_tiles(tiles, grid), height=h, width=w,
                color_stats=tiling.color_stats(image), seed=int(task.get("seed", cfg["seed_base"])))


def _denoise(dit, tiling, cfg, task, payload, progress):
    progress("denoise")
    latent = payload["latent"]
    grid = _grid(tiling, cfg, *latent.shape[-2:])
    noise = tiling.SpatialNoise(latent.shape, payload["seed"])
    tiles = (dit.denoise(spec.crop(latent), noise.tile(spec)).cpu() for spec in grid.tiles())
    return {**payload, "latent": tiling.blend_tiles(tiles, grid)}


def _denoise_batch(dit, tiling, cfg, items, progress):
    import torch

    batch_size = max(1, int(cfg.get("dit_batch_size", 1)))
    if batch_size <= 1:
        results = []
        for task, payload in items:
            try:
                results.append(_denoise(dit, tiling, cfg, task, payload, partial(progress, task.get("slug"))))
            except Exception as exc:
                results.append(exc)
        return results

    plans = []
    grouped = {}
    for item_idx, (task, payload) in enumerate(items):
        progress(task.get("slug"), "denoise")
        latent = payload["latent"]
        grid = _grid(tiling, cfg, *latent.shape[-2:])
        noise = tiling.SpatialNoise(latent.shape, payload["seed"])
        specs = list(grid.tiles())
        plans.append((payload, grid, [None] * len(specs)))
        for tile_idx, spec in enumerate(specs):
            grouped.setdefault((spec.height, spec.width), []).append(
                (item_idx, tile_idx, spec.crop(latent), noise.tile(spec))
            )

    for group in grouped.values():
        for offset in range(0, len(group), batch_size):
            chunk = group[offset:offset + batch_size]
            batched_lat = torch.cat([entry[2] for entry in chunk], dim=0)
            batched_eps = torch.cat([entry[3] for entry in chunk], dim=0)
            denoised = dit.denoise(batched_lat, batched_eps).cpu()
            for out_idx, (item_idx, tile_idx, _, _) in enumerate(chunk):
                plans[item_idx][2][tile_idx] = denoised[out_idx:out_idx + 1]

    return [{**payload, "latent": tiling.blend_tiles(tile_outputs, grid)} for payload, grid, tile_outputs in plans]


def _decode(vae, tiling, cfg, task, payload, progress):
    progress("decode")
    latent = payload["latent"]
    grid = _grid(tiling, cfg, *latent.shape[-2:])
    tiles = (vae.decode(tile).float().cpu() for tile in tiling.extract_tiles(latent, grid))
    image = tiling.blend_tiles(tiles, grid.scaled(8))[..., :payload["height"], :payload["width"]]
    if cfg["grading_strength"]:
        image = tiling.apply_global_grading(image, payload["color_stats"], cfg["grading_strength"])
    return image[0].clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0).contiguous()


def _save_payload(task, result):
    import torch

    path = task["_output_dir"] / (task["slug"] + ".pt")
    with shards.atomic_output(path) as tmp:
        torch.save(result, tmp)
    return path, {}


def _save_image(root, cfg, task, pixels):
    from PIL import Image

    fmt = task["output_format"].lower().lstrip(".")
    if "." + fmt not in shards.IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported output format {fmt}")
    path = task["_output_dir"] / f"{task['slug']}.{fmt}"
    with shards.atomic_output(path) as tmp:
        Image.fromarray(pixels.numpy()).save(tmp, format="JPEG" if fmt in ("jpg", "jpeg") else fmt.upper())
    return shards.publish_file(path, root, f"runs/{cfg['run_name']}/{path.name}")


def _stage(role, worker_id, cfg, code):
    tiling = import_module(f"{pipeline.__package__}.tiling")
    engine = _load_engine(role, cfg, code)
    compute = {"embed": _embed, "dit": _denoise, "vae": _decode}[role]
    compute_batch = partial(_denoise_batch, engine, tiling, cfg) if role == "dit" else None
    handler = pipeline.FunctionStage(load=partial(_load_image, code, cfg) if role == "embed" else _load_payload,
                                     compute=partial(compute, engine, tiling, cfg),
                                     compute_batch=compute_batch,
                                     save=partial(_save_image, code.parent, cfg) if role == "vae" else _save_payload)
    return shard_worker.run_stage(role, worker_id, cfg, code, handler, batch=(role == "dit"))


def _run_stages(roles, worker_id, cfg, code):
    for role in roles:
        status = _stage(role, worker_id, cfg, code)
        if status:
            return status
        # Release module and bound-forward cycles before the next model allocation.
        gc.collect()
    return 0


def _dual_gpu_devices():
    import torch

    mask = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if mask.strip().lower() == "all":
        os.environ.pop("CUDA_VISIBLE_DEVICES")
    try:
        count = torch.cuda.device_count()
    finally:
        if mask.strip().lower() == "all":
            os.environ["CUDA_VISIBLE_DEVICES"] = mask
    if count < 2:
        return ()
    return [s.strip() for s in mask.split(",")][:2] if mask and mask.strip().lower() != "all" else ["0", "1"]


def _embed_vae(worker_id, cfg, code, argv):
    """On T4x2 run the encoder and decoder in separate, GPU-pinned processes."""
    devices = _dual_gpu_devices()
    if not devices:
        return _run_stages(("embed", "vae"), worker_id, cfg, code)
    script = next((p for p in (source, code / SCRIPT, SCRIPTS / SCRIPT) if p.name == SCRIPT and p.is_file()), None)
    if script is None:
        raise FileNotFoundError(f"Place {SCRIPT} in {code} to launch dual-GPU workers")
    checkpoint = _checkpoint("vae", cfg, code)
    children = []
    try:
        for role, gpu in zip(("embed", "vae"), devices, strict=True):
            args = [*argv, "--role", role, "--worker-id", f"{worker_id}-{role}", "--vae-path", str(checkpoint)]
            children.append(subprocess.Popen([sys.executable, "-u", str(script), *args],
                                             env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}))
        while children:
            for child in children.copy():
                status = child.poll()
                if status is not None:
                    if status:
                        return status
                    children.remove(child)
            if children:
                time.sleep(0.25)
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--worker-id")
    parser.add_argument("--dry-run", action="store_true", default=os.getenv("CU_DRY_RUN") == "1")
    parser.add_argument("--quant-mode", choices=("none", "int8_convrot", "fp8_e4m3"))
    parser.add_argument("--compile-mode", choices=("none", "regional", "full"))
    parser.add_argument("--attention-backend", choices=("auto", "sdpa", "sageattention"))
    for key in ("run-name", "cache-dir", "dit-path", "vae-path", "lora-path"):
        parser.add_argument("--" + key)
    for key, kind in (("tile-size", int), ("overlap", int), ("lora-scale", float), ("scale", float), ("dit-batch-size", int)):
        parser.add_argument("--" + key, type=kind)
    parser.add_argument("--quant-txt", action=argparse.BooleanOptionalAction, default=None)
    shard_worker.add_arguments(parser)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(argv)
    env = _json(Path("/tmp/.cu_worker_env.json"))
    role = args.role or os.getenv("COLAB_ULTRA_WORKER_ROLE") or env.get("role")
    worker_id = args.worker_id or os.getenv("COLAB_ULTRA_WORKER_ID") or env.get("worker_id") or socket.gethostname()
    if role not in ROLES or not shards.safe_name(worker_id):
        parser.error("Expected a supported worker role and a safe worker id")
    code = Path.cwd() if Path.cwd().name == "code" else Path.cwd() / "code"
    cfg = _settings(code, args, role)
    if args.dry_run:
        print(f"role={role} worker_id={worker_id} run_name={cfg['run_name']} compile_mode={cfg['compile_mode']}")
        return 0
    _runtime_dependencies()
    if role == "embed_vae":
        return _embed_vae(worker_id, cfg, code, argv)
    return _run_stages(("embed", "dit", "vae") if role == "all" else (role,), worker_id, cfg, code)


if __name__ == "__main__":
    result = main(sys.argv[1:] if Path(sys.argv[0]).name == SCRIPT else [])
    if result:
        raise SystemExit(result)

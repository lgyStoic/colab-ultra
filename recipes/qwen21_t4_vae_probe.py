#!/usr/bin/env python3
"""Measure Qwen-Image-2.1-Turbo VAE decode on cuda:0."""

import argparse
import gc
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

DRIVE_ROOT = Path("/content/drive/MyDrive")
SCRIPTS = DRIVE_ROOT / "ColabUltra/scripts"
OUTPUT = DRIVE_ROOT / "ColabUltra/qwen21_test/runs/t4_vae_probe/summary.json"
MODEL = "qwen-image-2.1-turbo"
VARIANT = "bf16"
MODEL_DIR = Path("/content/models") / MODEL / VARIANT
CHECKPOINT = "vae/diffusion_pytorch_model.safetensors"
FILES = {
    name: f"hf://Qwen/Qwen-Image-2.1-Turbo/{name}"
    for name in ("vae/config.json", CHECKPOINT)
}
CASES = (
    (1024, "fp32", False),
    (1024, "fp16", False),
    (1024, "bf16", False),
    (2048, "fp16", False),
    (2048, "bf16", False),
    (2048, "fp32", False),
    (2048, "fp16", True),
    (2048, "fp32", True),
)
SEED = 42
TILE = 1024
STRIDE = 896
DRIVE_FILES = "https://www.googleapis.com/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"


class Drive:
    def __init__(self, token):
        import requests

        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def request(self, method, url=DRIVE_FILES, **kwargs):
        response = self.session.request(method, url, timeout=60, **kwargs)
        response.raise_for_status()
        return response

    def children(self, parent, condition=""):
        params = {
            "q": f"'{parent}' in parents and trashed = false{condition}",
            "fields": "nextPageToken,files(id,name,mimeType)",
            "pageSize": 100,
        }
        while True:
            page = self.request("GET", params=params).json()
            yield from page.get("files", [])
            if "nextPageToken" not in page:
                return
            params["pageToken"] = page["nextPageToken"]

    def folder(self, parts, *, create=False):
        parent = "root"
        for name in parts:
            condition = f" and name = '{name}' and mimeType = '{FOLDER_MIME}'"
            entry = next(self.children(parent, condition), None)
            if entry is None:
                if not create:
                    raise FileNotFoundError("/".join(parts))
                entry = self.request("POST", json={
                    "name": name, "mimeType": FOLDER_MIME, "parents": [parent],
                }).json()
            parent = entry["id"]
        return parent

    def download_python_tree(self, parent, dest):
        dest.mkdir()
        for entry in self.children(parent):
            name = entry["name"]
            if name != Path(name).name or name.startswith((".", "__pycache__")):
                continue
            target = dest / name
            if entry["mimeType"] == FOLDER_MIME:
                self.download_python_tree(entry["id"], target)
            elif name.endswith(".py"):
                response = self.request("GET", f"{DRIVE_FILES}/{entry['id']}", params={"alt": "media"})
                target.write_bytes(response.content)

    def publish_summary(self, path):
        parent = self.folder(path.relative_to(DRIVE_ROOT).parts[:-1], create=True)
        existing = next(self.children(parent, f" and name = '{path.name}' and mimeType != '{FOLDER_MIME}'"), None)
        url = "https://www.googleapis.com/upload/drive/v3/files"
        method = "PATCH" if existing else "POST"
        if existing:
            url = f"{url}/{existing['id']}"
        metadata = {"name": path.name}
        if not existing:
            metadata["parents"] = [parent]
        response = self.request(
            method, url, params={"uploadType": "resumable"}, json=metadata,
            headers={"X-Upload-Content-Type": "application/json",
                     "X-Upload-Content-Length": str(path.stat().st_size)},
        )
        with path.open("rb") as handle:
            self.request("PUT", response.headers["Location"], data=handle,
                         headers={"Content-Type": "application/json"})


def ensure_qwen_import(drive):
    try:
        importlib.import_module("qwen21_infer")
        return
    except ModuleNotFoundError as exc:
        if exc.name != "qwen21_infer" or drive is None:
            raise

    parent = drive.folder(("ColabUltra", "scripts", "qwen21_infer"))
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SCRIPTS) as temp:
        staged = Path(temp) / "qwen21_infer"
        drive.download_python_tree(parent, staged)
        if not (staged / "__init__.py").is_file():
            raise FileNotFoundError("ColabUltra/scripts/qwen21_infer/__init__.py")
        staged.replace(SCRIPTS / staged.name)
    importlib.invalidate_caches()
    importlib.import_module("qwen21_infer")


def describe_case(size, precision, tiled):
    mode = f"tiled (tile={TILE}, stride={STRIDE})" if tiled else "untiled"
    return f"{size}x{size} {precision} {mode}"


def run_case(torch, device, size, dtype, tiled, result):
    from qwen21_infer import QwenImage21VAE, QwenImage21VAEConfig
    from qwen21_infer.runtime.loader import load_safetensors

    config = QwenImage21VAEConfig.from_json(MODEL_DIR / "vae/config.json")
    with torch.device("meta"):
        vae = QwenImage21VAE(config).eval()
    load_safetensors(vae, MODEL_DIR / CHECKPOINT, device=device, dtype_override=dtype)
    if tiled:
        vae.enable_tiling(tile_sample_min_height=TILE, tile_sample_min_width=TILE,
                          tile_sample_stride_height=STRIDE, tile_sample_stride_width=STRIDE)

    side = size // config.scale_factor_spatial
    generator = torch.Generator().manual_seed(SEED)
    with torch.inference_mode():
        latent = torch.randn((1, config.z_dim, 1, side, side), generator=generator, dtype=torch.float32)
        normalized = vae.normalize_latents(latent).to(device=device, dtype=dtype)
        decoded_input = vae.denormalize_latents(normalized)
        finite = True
        for timing in ("cold_sec", "warm_sec"):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            out = vae.decode(decoded_input)
            torch.cuda.synchronize(device)
            result[timing] = time.perf_counter() - start
            finite = bool(torch.isfinite(out).all().item()) and finite
            if timing == "cold_sec":
                del out
        result["finite"] = finite
        if finite:
            # Use the same RGBA quantization as the pipeline worker, on CPU.
            return out.cpu().float().mul_(0.5).add_(0.5).clamp_(0, 1).mul_(255).round_().to(torch.uint8)
    return None


def compare_pixels(torch, results, pixels):
    for (size, precision, tiled), result in zip(CASES, results):
        reference = (size, "fp32", False)
        if size == 2048 and reference not in pixels:
            reference = (size, "fp32", True)
        case = (size, precision, tiled)
        if case not in pixels or reference not in pixels:
            continue
        delta = pixels[case].to(torch.int16).sub_(pixels[reference]).abs_()
        result["reference"] = describe_case(*reference)
        result["max_pixel_diff"] = delta.max().item()
        result["mean_pixel_diff"] = delta.float().mean().item()


def print_summary(results):
    columns = (
        ("status", "Status", ""),
        ("cold_sec", "Cold (s)", ".3f"),
        ("warm_sec", "Warm (s)", ".3f"),
        ("peak_vram_gb", "Peak GiB", ".2f"),
        ("finite", "Finite", ""),
        ("max_pixel_diff", "Max diff", "d"),
        ("mean_pixel_diff", "Mean diff", ".4f"),
    )
    print(f"{'Case':<43}" + "".join(f"{title:>11}" for _, title, _ in columns))
    for result in results:
        values = []
        for key, _, spec in columns:
            value = result[key]
            values.append("-" if value is None else format(value, spec))
        print(f"{result['case']:<43}" + "".join(f"{value:>11}" for value in values))
        if result["status"] == "ERROR":
            print(f"  {result['error']}")


def run_probe():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))

    import torch
    from cu_remote import models

    kaggle = os.environ.get("COLAB_ULTRA_KAGGLE") == "1"
    token = os.environ.get("COLAB_ULTRA_DRIVE_TOKEN") or os.environ.get("DRIVE_ACCESS_TOKEN")
    if kaggle and not token:
        raise RuntimeError("Kaggle requires COLAB_ULTRA_DRIVE_TOKEN to access Google Drive")
    drive = Drive(token) if kaggle else None
    ensure_qwen_import(drive)
    if kaggle:
        os.environ.setdefault("DRIVE_ACCESS_TOKEN", token)
    models.ensure(MODEL, VARIANT, FILES, to=MODEL_DIR)

    device = torch.device("cuda:0")
    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    results = []
    pixels = {}
    for size, precision, tiled in CASES:
        gc.collect()
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        result = {
            "case": describe_case(size, precision, tiled),
            "width": size, "height": size, "dtype": precision, "tiled": tiled,
            "tile": TILE if tiled else None, "stride": STRIDE if tiled else None,
            "status": "OK", "cold_sec": None, "warm_sec": None, "finite": None,
            "reference": None, "max_pixel_diff": None, "mean_pixel_diff": None,
        }
        try:
            image = run_case(torch, device, size, dtypes[precision], tiled, result)
            if image is not None:
                pixels[size, precision, tiled] = image
        except torch.cuda.OutOfMemoryError:
            result["status"] = "OOM"
        except (RuntimeError, NotImplementedError) as exc:
            # T4 may lack kernels for some bf16 operations.
            result["status"] = "ERROR"
            result["error"] = str(exc)
        result["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
        results.append(result)

    compare_pixels(torch, results, pixels)
    print_summary(results)
    summary = {"device": str(device), "gpu": torch.cuda.get_device_name(device), "seed": SEED, "cases": results}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT.parent) as temp:
        staged = Path(temp) / OUTPUT.name
        staged.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staged.replace(OUTPUT)
    if drive:
        drive.publish_summary(OUTPUT)
    print(f"Summary: {OUTPUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the probe plan and exit.")
    args, _ = parser.parse_known_args()
    if args.dry_run or os.environ.get("CU_DRY_RUN") == "1":
        print(f"Stage VAE files into {MODEL_DIR}:")
        for name, source in FILES.items():
            print(f"  {name} <- {source}")
        print(f"Decode cases on cuda:0 (seed={SEED}):")
        for case in CASES:
            print(f"  {describe_case(*case)}")
        print(f"Summary: {OUTPUT}")
        return
    run_probe()


if __name__ == "__main__":
    main()

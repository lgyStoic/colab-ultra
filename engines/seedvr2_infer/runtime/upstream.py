"""Load the pinned standalone model classes without starting the ComfyUI pipeline."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

REVISION = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
REPO = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
REFERENCE = Path("/tmp/seedvr2_upstream_ref")
REMOTE = Path("/content/seedvr2_upstream")


def _clone(dest):
    """Publish a complete pinned tree, also when two roles start together."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        tree = Path(tmp) / "upstream"
        subprocess.run(["git", "init", "-q", str(tree)], check=True)
        subprocess.run(["git", "-C", str(tree), "fetch", "--depth=1", REPO, REVISION], check=True)
        subprocess.run(["git", "-C", str(tree), "switch", "--detach", "FETCH_HEAD"], check=True)
        try:
            tree.rename(dest)
        except OSError:
            if not (dest / "configs_7b/main.yaml").is_file():
                raise


def resolve_upstream():
    """An explicit directory takes precedence over the local reference and Colab cache."""
    override = os.getenv("SEEDVR2_UPSTREAM_DIR")
    candidates = [Path(override).expanduser()] if override else []
    candidates.extend((REFERENCE, REMOTE))
    directory = next((path for path in candidates if (path / "configs_7b/main.yaml").is_file()), REMOTE)
    if not directory.exists():
        _clone(directory)
    directory = directory.resolve()
    if not (directory / "configs_7b/main.yaml").is_file():
        raise FileNotFoundError(f"Missing SeedVR2 7B configuration under {directory}")
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return directory


def load_model(kind, checkpoint):
    """Construct on meta and assign the local safetensors without a second weight copy."""
    import torch
    from safetensors.torch import load_file

    root = resolve_upstream()
    from omegaconf import OmegaConf
    from src.common.config import create_object, load_config

    cfg = load_config(str(root / "configs_7b/main.yaml"))[kind].model
    if kind == "vae":
        cfg = OmegaConf.merge(cfg, load_config(str(root / "src/models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml")))
    with torch.device("meta"):
        model = create_object(cfg)
    model.load_state_dict(load_file(str(checkpoint)), strict=True, assign=True)
    # RotaryEmbedding's non-persistent dummy and cache buffers are absent on disk.
    for module in model.modules():
        for name, buf in module.named_buffers(recurse=False):
            if buf.is_meta:
                setattr(module, name, torch.zeros_like(buf, device="cpu"))
    return model.eval().requires_grad_(False)

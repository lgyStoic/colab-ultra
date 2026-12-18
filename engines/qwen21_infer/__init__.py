"""Standalone Qwen-Image-2.1-Turbo inference."""

from importlib import import_module

from .config import QwenImage21DiTConfig, QwenImage21TurboScheduleConfig, QwenImage21VAEConfig

__all__ = [
    "QwenImage21DiTConfig", "QwenImage21VAEConfig", "QwenImage21TurboScheduleConfig",
    "QwenImage21DiT", "QwenImage21KVCache", "QwenImage21VAE",
    "QwenImage21TurboScheduler", "QwenImage21TurboPipeline", "quantize_dit_int8",
]

_MODEL_EXPORTS = {
    "QwenImage21DiT": ".models.dit",
    "QwenImage21KVCache": ".models.dit",
    "QwenImage21VAE": ".models.vae",
    "QwenImage21TurboScheduler": ".runtime.scheduler",
    "QwenImage21TurboPipeline": ".pipeline",
    "quantize_dit_int8": ".ops.quant",
}


def __getattr__(name):
    if name not in _MODEL_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODEL_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

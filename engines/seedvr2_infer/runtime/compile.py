"""Keep the variable-resolution input and output packing outside compiled regions."""
import os
from pathlib import Path
from collections import defaultdict

import torch


def configure_compile_cache(cache_dir):
    for variable, folder in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton")):
        path = Path(cache_dir).expanduser().resolve() / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)


def compile_dit(dit, mode="regional", **kwargs):
    if mode == "full":
        return torch.compile(dit, **kwargs)
    if mode == "regional":
        dynamo = torch._dynamo.config
        dynamo.cache_size_limit = max(64, dynamo.cache_size_limit)
        dynamo.accumulated_cache_size_limit = max(256, dynamo.accumulated_cache_size_limit)
        torch._inductor.config.coordinate_descent_tuning = False
        kwargs.setdefault("dynamic", True)
        families = defaultdict(list)
        for block in dit.blocks:
            # Precision exceptions such as the final dense block have a different
            # module tree and cannot reuse the packed blocks' compiled region.
            families[tuple(type(m) for m in block.modules())].append(block)
        for family in families.values():
            if len(family) > 1:
                for block in family:
                    block.compile(**kwargs)
    elif mode != "none":
        raise ValueError(f"Unknown compile mode {mode!r}")
    return dit

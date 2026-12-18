"""Exercise the public import boundary in fresh Python interpreters."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def run(script):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "engines")
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_import_without_torch():
    run("""
import sys
import qwen21_infer
assert not {'torch', 'numpy', 'PIL', 'safetensors', 'diffusers', 'transformers',
            'accelerate', 'einops', 'torchvision'} & sys.modules.keys()
""")


def test_lazy_exports():
    pytest.importorskip("torch")
    run("""
import sys
import qwen21_infer
for name in qwen21_infer.__all__:
    getattr(qwen21_infer, name)
bad = {'diffusers', 'transformers', 'accelerate', 'einops', 'torchvision'} & sys.modules.keys()
assert not bad, bad
""")

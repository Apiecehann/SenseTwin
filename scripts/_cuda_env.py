"""Ensure pip/uv-installed NVIDIA CUDA/cuDNN libraries take precedence over older system /usr/local/cuda."""
from __future__ import annotations

import glob
import os
from pathlib import Path
import sys


def ensure_venv_cuda_ld_path() -> None:
    if sys.platform != "linux" or os.environ.get("_SENSETWIN_CUDA_ENV_SET") == "1":
        return
    site_pkgs = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    nv_libs = sorted(glob.glob(str(site_pkgs / "nvidia/*/lib")))
    if not nv_libs:
        return
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    cur_parts = [p for p in cur.split(":") if p]
    if all(p in cur_parts[: len(nv_libs) + 2] for p in nv_libs):
        return
    merged = nv_libs + [p for p in cur_parts if p not in nv_libs]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    env["_SENSETWIN_CUDA_ENV_SET"] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], env)

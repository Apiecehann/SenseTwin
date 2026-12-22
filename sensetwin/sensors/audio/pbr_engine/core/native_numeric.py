"""Own contiguous numerical job buffers through synchronous publication."""

import ctypes
from functools import lru_cache
from operator import index
import os

import numpy as np

from .native_batch import NativeBatch, PbrJobKind, make_job


@lru_cache(maxsize=2)
def _load(path):
    if not path:
        from scripts.build_native import library_path
        from sensetwin.paths import REPO_ROOT

        path = library_path(REPO_ROOT / "build/native", "pbr_principled")
    batch = NativeBatch(ctypes.CDLL(str(path)))
    try:
        batch.run([])
    except ValueError as exc:
        raise RuntimeError(f"Expected PBR ABI v3 at {path}") from exc
    return batch


def _checked(value, minimum=0):
    integer = index(value)
    if not minimum <= integer <= np.iinfo(np.int32).max:
        raise ValueError(f"Invalid numeric ABI integer {integer}")
    return integer


def _submit(batch, job, location):
    try:
        batch.run([job])
    except (ValueError, RuntimeError) as exc:
        op = job.data.numeric.operation
        detail = f"Numeric operation {op}"
        if location[0] >= 0:
            detail += f" at index {location[0]}"
        failure = type(exc)(f"{detail} failed ({exc})")
        failure.error_index = int(location[0])
        raise failure from exc


def submit(operation, params, inputs, n_output, batch):
    if batch is None:
        batch = _load(os.getenv("PBR_NATIVE_LIB")
                      or os.getenv("SENSETWIN_PBR_SDT_LIBRARY"))
    params = np.require(params, dtype=np.float64, requirements=["C", "A"])
    inputs = np.require(inputs, dtype=np.float64, requirements=["C", "A"])
    result = np.empty(_checked(n_output, 1), dtype=np.float64)
    location = np.array([-1], dtype=np.int32)
    job = make_job(
        PbrJobKind.NUMERIC, operation=_checked(operation, 1),
        n_params=_checked(params.size), n_input=_checked(inputs.size),
        n_output=result.size, params=params, input=inputs,
        output=result, error_index=location)
    _submit(batch, job, location)
    return result

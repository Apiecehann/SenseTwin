"""Test helpers that submit low-level jobs through the sole production ABI."""
from __future__ import annotations

import ctypes as C

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi


def run_job(library, kind, *, sample_rate=48000.0, **fields):
    """Run one job and return its descriptor status without raising."""
    fields = {name: _array_value(name, value)
              for name, value in fields.items()}
    job = abi.make_job(kind, sample_rate=sample_rate, **fields)
    batch = abi.NativeBatch(library)
    jobs = (abi.PbrJob * 1)(job)
    statuses = np.zeros(1, dtype=np.int32)
    options = abi.PbrBatchOptions(8, abi.PBR_JOB_ABI_VERSION)
    owners = list(job._owners)
    code = batch._run_jobs(jobs, 1, C.byref(options),
                           statuses.ctypes.data_as(abi.Int32Ptr))
    if code:
        return code
    return int(statuses[0])


def _array_value(name, value):
    if not isinstance(value, (list, tuple)):
        return value
    dtype = np.int32 if name == "checkpoints" else np.float64
    return np.asarray(value, dtype=dtype)

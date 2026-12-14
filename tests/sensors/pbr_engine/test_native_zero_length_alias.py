"""Zero-length native input ranges must not alias real outputs."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np
import pytest

from test_native_moving_distance import _native_inputs, _problem
from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi
from sensetwin.sensors.audio.pbr_engine.render.native_moving_distance import (
    moving_distance_job,
)

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = (
    (Path(os.environ["PBR_NATIVE_LIB"]),)
    if os.environ.get("PBR_NATIVE_LIB") else
    (ROOT / "build/native/Release/pbr_principled.dll",)
)


@pytest.fixture(params=CANDIDATES, ids=lambda path: path.parent.parent.name)
def native_batch(request):
    path = request.param
    if not path.is_file():
        pytest.skip("native moving-distance library not available")
    return abi.NativeBatch(C.CDLL(str(path)))


@pytest.mark.parametrize("offset", (0, 8, 64))
def test_zero_length_optional_input_does_not_alias_output(native_batch, offset):
    arrays = _native_inputs(_problem())
    moving, distances, _flags = moving_distance_job(
        *arrays, sample_rate=1000.0)
    prepare = abi.make_job(
        abi.PbrJobKind.PREPARE_IMPACT_PULSES, n_events=0, pulse_stride=0,
        n_samples=1)
    prepare.data.prepare_pulses.events = C.cast(
        C.c_void_p(distances.ctypes.data + offset), abi.DoublePtr)
    np.testing.assert_array_equal(native_batch.run([moving, prepare]), [0, 0])

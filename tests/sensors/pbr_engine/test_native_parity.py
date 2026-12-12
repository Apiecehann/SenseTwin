"""Parity between native generic jobs and the independent Python oracle."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np
import pytest

from job_adapter import run_job
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind

ROOT = Path(__file__).resolve().parents[3]
SR = 48000
CANDIDATES = (
    Path(os.environ["PBR_NATIVE_LIB"]) if os.environ.get("PBR_NATIVE_LIB")
    else None,
    ROOT / "build/native-tbb-d3/Release/pbr_principled.dll",
    ROOT / "build/native-serial-d3/Release/pbr_principled.dll",
    ROOT / "build/native-sdt-stub-d3/Release/pbr_principled.dll",
    ROOT / "build/native/Release/pbr_principled.dll",
    ROOT / "build/native/pbr_principled.dll",
    ROOT / "build/native-sdt-gate/Release/pbr_sdt.dll",
    ROOT / "build/native-sdt-gate/pbr_sdt.dll",
)


def _library():
    for candidate in CANDIDATES:
        if candidate is not None and candidate.is_file():
            return C.CDLL(str(candidate))
    return None


@pytest.fixture(scope="session")
def native_lib():
    lib = _library()
    if lib is None:
        pytest.skip("native principled kernel not built")
    return lib


def _case():
    event = np.array([[.010, .50, .10, 1e6, 0., 1e-4]])
    return dict(
        event=event,
        modes_a=np.array([[1000., .20, 1., 1.], [2500., .12, 1., .5]]),
        modes_b=np.array([[1500., .30, .8, .7]]),
        quad_a=np.array([.010, .002]), quad_b=np.array([.004]),
        pickup_a=np.array([[1., .6]]), pickup_b=np.array([[.8]]))


def _buffers(n=2048, stride=512):
    return dict(audio=np.zeros(n), force=np.zeros(n), df=np.zeros(n),
                pulses=np.zeros((1, stride)), derivatives=np.zeros((1, stride)))


def _invoke(symbol, case, buffers, *, quads=True):
    n = len(buffers["audio"])
    return run_job(
        symbol, PbrJobKind.IMPACT, sample_rate=SR,
        modes_a=case["modes_a"], n_modes_a=len(case["modes_a"]),
        quad_a=case["quad_a"] if quads else None,
        pickup_a=case["pickup_a"], modes_b=case["modes_b"],
        n_modes_b=len(case["modes_b"]),
        quad_b=case["quad_b"] if quads else None,
        pickup_b=case["pickup_b"], events=case["event"],
        n_events=len(case["event"]), seating_decay=np.ones(n),
        out_audio=buffers["audio"], out_force=buffers["force"],
        out_dforce_dt=buffers["df"], out_event_force=buffers["pulses"],
        out_event_dforce_dt=buffers["derivatives"],
        pulse_stride=buffers["pulses"].shape[1], n_samples=n)


def test_native_principled_kernel_matches_reference(native_lib):
    native, reference = _buffers(), _buffers()
    assert _invoke(native_lib, _case(), native) == 0
    assert _invoke(ReferenceSymbol(), _case(), reference) == 0
    for key in ("audio", "force", "df", "pulses"):
        scale = max(float(np.max(np.abs(reference[key]))), 1e-30)
        np.testing.assert_allclose(native[key], reference[key], rtol=1e-9,
                                   atol=scale * 1e-9)


def test_native_principled_kernel_is_deterministic(native_lib):
    first, second = _buffers(), _buffers()
    assert _invoke(native_lib, _case(), first) == 0
    assert _invoke(native_lib, _case(), second) == 0
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


@pytest.mark.parametrize("missing", ["force", "df"])
def test_generic_impact_rejects_null_outputs_without_writes(native_lib, missing):
    case = _case()
    buffers = _buffers()
    for values in buffers.values():
        values.fill(7.0)
    fields = dict(
        modes_a=case["modes_a"], n_modes_a=2, quad_a=case["quad_a"],
        pickup_a=case["pickup_a"], modes_b=case["modes_b"], n_modes_b=1,
        quad_b=case["quad_b"], pickup_b=case["pickup_b"],
        events=case["event"], n_events=1, seating_decay=np.ones(2048),
        out_audio=buffers["audio"], out_force=buffers["force"],
        out_dforce_dt=buffers["df"], out_event_force=buffers["pulses"],
        out_event_dforce_dt=buffers["derivatives"], pulse_stride=512,
        n_samples=2048)
    fields["out_force" if missing == "force" else "out_dforce_dt"] = None
    assert run_job(native_lib, PbrJobKind.IMPACT, sample_rate=SR, **fields) == -1
    for key, values in buffers.items():
        if key != missing:
            np.testing.assert_array_equal(values, 7.0)


def test_native_principled_kernel_rejects_bad_input(native_lib):
    case = _case()
    bad = dict(case, event=np.array([[-1., .5, .1, 1e6, 0., 1e-4]]))
    assert _invoke(native_lib, bad, _buffers()) == -2
    bad = dict(case, event=np.array([[.01, 0., .1, 1e6, 0., 1e-4]]))
    assert _invoke(native_lib, bad, _buffers()) == -3

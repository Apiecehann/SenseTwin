"""Native listener ABI parity against the independent Python pole bank."""
from __future__ import annotations

import numpy as np
import pytest

from job_adapter import run_job
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind
from test_native_parity import SR, _buffers, _case, _invoke, native_lib


def _listener_shape(count, stride):
    return (count,) if stride == 0 else (count, stride)


def _listener_case(n, stride):
    case = _case()
    t = np.arange(n, dtype=np.float64) / SR
    shape = lambda count: _listener_shape(count, stride)
    real_a = np.linspace(1.2, -0.7, int(np.prod(shape(2)))).reshape(shape(2))
    imag_a = np.linspace(0.3, 0.2, int(np.prod(shape(2)))).reshape(shape(2))
    real_b = np.linspace(0.8, 0.4, int(np.prod(shape(1)))).reshape(shape(1))
    imag_b = np.linspace(-0.15, 0.05, int(np.prod(shape(1)))).reshape(shape(1))
    if stride:
        for values in (real_a, imag_a, real_b, imag_b):
            values *= 0.6 + 0.4 * np.cos(2.0 * np.pi * 37.0 * t)
    return dict(case, real_a=real_a, imag_a=imag_a, real_b=real_b,
                imag_b=imag_b, listener_stride=stride)


def _channel(case, key, suppress):
    return None if suppress else case.get(key)


def _bank_count(case, key):
    values = case[key]
    return 0 if values is None else len(values)


def _invoke_listener(symbol, case, buffers, *, listener_stride=None,
                     null_real=False, null_imag=False, null_quads=False,
                     reference=False):
    n = len(buffers["audio"])
    stride = buffers["pulses"].shape[1]
    if listener_stride is None:
        listener_stride = case["listener_stride"]
    return run_job(
        symbol, PbrJobKind.IMPACT, sample_rate=SR,
        modes_a=case["modes_a"], n_modes_a=_bank_count(case, "modes_a"),
        quad_a=_channel(case, "quad_a", null_quads),
        listener_real_a=_channel(case, "real_a", null_real),
        listener_imag_a=_channel(case, "imag_a", null_imag),
        listener_stride=listener_stride, listener_readout=True,
        pickup_a=case["pickup_a"], modes_b=case["modes_b"],
        n_modes_b=_bank_count(case, "modes_b"),
        quad_b=_channel(case, "quad_b", null_quads),
        listener_real_b=_channel(case, "real_b", null_real),
        listener_imag_b=_channel(case, "imag_b", null_imag),
        pickup_b=case["pickup_b"], events=case["event"],
        n_events=len(case["event"]), seating_decay=np.ones(n),
        out_audio=buffers["audio"], out_force=buffers["force"],
        out_dforce_dt=buffers["df"], out_event_force=buffers["pulses"],
        out_event_dforce_dt=buffers["derivatives"],
        pulse_stride=stride, n_samples=n)


def _assert_same(native, reference):
    for key in ("force", "df", "pulses", "derivatives"):
        scale = max(float(np.max(np.abs(reference[key]))), 1.0e-30)
        np.testing.assert_allclose(native[key], reference[key], rtol=1e-9,
                                   atol=scale * 1e-9)
    scale = max(float(np.max(np.abs(reference["audio"]))), 1.0e-30)
    np.testing.assert_allclose(native["audio"], reference["audio"], rtol=1e-9,
                               atol=scale * 1e-9)


@pytest.mark.parametrize("listener_stride", [0, 2048], ids=["scalar", "tracks"])
def test_native_listener_matches_independent_reference(native_lib,
                                                       listener_stride):
    case = _listener_case(2048, listener_stride)
    native, reference = _buffers(), _buffers()
    assert _invoke_listener(native_lib, case, native) == 0
    method = ReferenceSymbol()
    assert _invoke_listener(method, case, reference, reference=True) == 0
    _assert_same(native, reference)


def test_native_listener_is_deterministic(native_lib):
    case = _listener_case(2048, 2048)
    first, second = _buffers(), _buffers()
    assert _invoke_listener(native_lib, case, first) == 0
    assert _invoke_listener(native_lib, case, second) == 0
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_native_listener_accepts_empty_banks(native_lib):
    case = _listener_case(2048, 0)
    case.update(modes_a=np.empty((0, 4)), modes_b=np.empty((0, 4)),
                pickup_a=np.empty((1, 0)), pickup_b=np.empty((1, 0)),
                quad_a=np.empty(0), quad_b=np.empty(0),
                real_a=np.empty(0), imag_a=np.empty(0),
                real_b=np.empty(0), imag_b=np.empty(0))
    native, reference = _buffers(), _buffers()
    assert _invoke_listener(native_lib, case, native) == 0
    method = ReferenceSymbol()
    assert _invoke_listener(method, case, reference, reference=True) == 0
    _assert_same(native, reference)
    np.testing.assert_array_equal(native["audio"], np.zeros(2048))
    assert np.max(np.abs(native["force"])) > 0.0


def test_native_listener_accepts_null_empty_banks(native_lib):
    case = _listener_case(2048, 0)
    case.update(modes_a=None, modes_b=None, pickup_a=None, pickup_b=None,
                quad_a=None, quad_b=None, real_a=None, imag_a=None,
                real_b=None, imag_b=None)
    native = _buffers()
    assert _invoke_listener(native_lib, case, native,
                            null_quads=True) == 0
    np.testing.assert_array_equal(native["audio"], np.zeros(2048))
    assert np.max(np.abs(native["force"])) > 0.0


def test_native_listener_null_gains_are_silent(native_lib):
    case = _listener_case(2048, 0)
    native = _buffers()
    assert _invoke_listener(native_lib, case, native,
                            null_real=True, null_imag=True) == 0
    np.testing.assert_array_equal(native["audio"], np.zeros(2048))


def test_native_listener_real_gain_only(native_lib):
    case = _listener_case(2048, 2048)
    native, reference = _buffers(), _buffers()
    method = ReferenceSymbol()
    assert _invoke_listener(native_lib, case, native, null_imag=True) == 0
    assert _invoke_listener(method, case, reference, null_imag=True,
                            reference=True) == 0
    _assert_same(native, reference)


@pytest.mark.parametrize("bad_stride", [-1, 1, 2047, 2049])
def test_native_listener_rejects_invalid_stride(native_lib, bad_stride):
    case = _listener_case(2048, 0)
    buffers = _buffers()
    for values in buffers.values():
        values.fill(7.0)
    assert _invoke_listener(native_lib, case, buffers,
                            listener_stride=bad_stride) == -1
    for values in buffers.values():
        np.testing.assert_array_equal(values, np.full_like(values, 7.0))

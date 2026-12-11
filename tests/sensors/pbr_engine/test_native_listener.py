"""Native listener ABI parity against the independent Python pole bank."""
from __future__ import annotations

import ctypes as C
import re

import numpy as np
import pytest

from reference_kernel import ReferenceSymbol
from test_native_parity import (ROOT, SR, _bind, _buffers, _case, _invoke,
                                native_lib)

SYMBOL = "sdt_pbr_render_principled_impacts_quad_listener"
ENGINE_DIR = ROOT / "sensetwin" / "sensors" / "audio" / "pbr_engine"


def _ptr(values):
    if values is None:
        return C.POINTER(C.c_double)()
    return np.ascontiguousarray(values, dtype=np.float64).ctypes.data_as(
        C.POINTER(C.c_double))


def _bind_listener(lib):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, SYMBOL)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, C.c_int, ptr,
                   ptr, C.c_int, ptr, ptr, ptr, ptr, ptr, C.c_int, ptr,
                   C.c_double, ptr, ptr, ptr, ptr, ptr, C.c_int, C.c_int]
    fn.restype = C.c_int
    return fn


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


def _argument_packer(reference):
    return (lambda values: values) if reference else _ptr


def _invoke_listener(symbol, case, buffers, *, listener_stride=None,
                     null_real=False, null_imag=False, null_quads=False,
                     reference=False):
    pack = _argument_packer(reference)
    n = len(buffers["audio"])
    stride = buffers["pulses"].shape[1]
    if listener_stride is None:
        listener_stride = case["listener_stride"]
    return symbol(
        pack(case["modes_a"]), _bank_count(case, "modes_a"),
        pack(_channel(case, "quad_a", null_quads)),
        pack(_channel(case, "real_a", null_real)),
        pack(_channel(case, "imag_a", null_imag)), listener_stride,
        pack(case["pickup_a"]),
        pack(case["modes_b"]), _bank_count(case, "modes_b"),
        pack(_channel(case, "quad_b", null_quads)),
        pack(_channel(case, "real_b", null_real)),
        pack(_channel(case, "imag_b", null_imag)), pack(case["pickup_b"]),
        pack(case["event"]), len(case["event"]), pack(np.ones(n)), SR,
        pack(buffers["audio"]), pack(buffers["force"]), pack(buffers["df"]),
        pack(buffers["pulses"]), pack(buffers["derivatives"]), stride, n,
    )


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
    assert _invoke_listener(_bind_listener(native_lib), case, native) == 0
    method = ReferenceSymbol().sdt_pbr_render_principled_impacts_quad_listener
    assert _invoke_listener(method, case, reference, reference=True) == 0
    _assert_same(native, reference)


def test_native_listener_is_deterministic(native_lib):
    case = _listener_case(2048, 2048)
    first, second = _buffers(), _buffers()
    fn = _bind_listener(native_lib)
    assert _invoke_listener(fn, case, first) == 0
    assert _invoke_listener(fn, case, second) == 0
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
    assert _invoke_listener(_bind_listener(native_lib), case, native) == 0
    method = ReferenceSymbol().sdt_pbr_render_principled_impacts_quad_listener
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
    assert _invoke_listener(_bind_listener(native_lib), case, native,
                            null_quads=True) == 0
    np.testing.assert_array_equal(native["audio"], np.zeros(2048))
    assert np.max(np.abs(native["force"])) > 0.0


def test_native_listener_null_gains_are_silent(native_lib):
    case = _listener_case(2048, 0)
    native = _buffers()
    assert _invoke_listener(_bind_listener(native_lib), case, native,
                            null_real=True, null_imag=True) == 0
    np.testing.assert_array_equal(native["audio"], np.zeros(2048))


def test_native_listener_real_gain_only(native_lib):
    case = _listener_case(2048, 2048)
    native, reference = _buffers(), _buffers()
    fn = _bind_listener(native_lib)
    method = ReferenceSymbol().sdt_pbr_render_principled_impacts_quad_listener
    assert _invoke_listener(fn, case, native, null_imag=True) == 0
    assert _invoke_listener(method, case, reference, null_imag=True,
                            reference=True) == 0
    _assert_same(native, reference)


@pytest.mark.parametrize("bad_stride", [-1, 1, 2047, 2049])
def test_native_listener_rejects_invalid_stride(native_lib, bad_stride):
    case = _listener_case(2048, 0)
    buffers = _buffers()
    for values in buffers.values():
        values.fill(7.0)
    assert _invoke_listener(_bind_listener(native_lib), case, buffers,
                            listener_stride=bad_stride) == -1
    for values in buffers.values():
        np.testing.assert_array_equal(values, np.full_like(values, 7.0))


def test_native_listener_export_parameter_order():
    source = (ENGINE_DIR / "native" / "principled_exports.cpp").read_text(
        encoding="utf-8")
    match = re.search(r"PBR_ABI int " + SYMBOL + r"\((.*?)\)", source, re.S)
    assert match is not None
    params = [part.split()[-1].lstrip("*") for part in match[1].split(",")]
    assert params == [
        "modes_a", "n_modes_a", "quad_a", "listener_real_a",
        "listener_imag_a", "listener_stride", "pickup_a", "modes_b",
        "n_modes_b", "quad_b", "listener_real_b", "listener_imag_b",
        "pickup_b", "events", "n_events", "seating_decay", "sample_rate",
        "out_listener_audio", "out_force", "out_dforce_dt", "event_force",
        "event_dforce_dt", "pulse_stride", "n_samples",
    ]


def test_legacy_quad_export_still_matches_reference(native_lib):
    case = _case()
    native, reference = _buffers(), _buffers()
    assert _invoke(_bind(native_lib), case, native) == 0
    method = ReferenceSymbol().sdt_pbr_render_principled_impacts_quad
    assert _invoke(method, case, reference) == 0
    for key in ("audio", "force", "df", "pulses", "derivatives"):
        np.testing.assert_allclose(native[key], reference[key], rtol=1e-9,
                                   atol=1e-12)

"""Analytic and Python-reference coverage for continuous native modal banks."""
from __future__ import annotations

import ctypes as C
import math
from types import SimpleNamespace

import numpy as np
import pytest

from test_native_parity import SR, native_lib

SYMBOL = "sdt_pbr_render_principled_bank_from_tracks"
N = 1024


def _ptr(values):
    if values is None:
        return C.POINTER(C.c_double)()
    values = np.ascontiguousarray(values, dtype=np.float64)
    return values.ctypes.data_as(C.POINTER(C.c_double))


def _bind(lib):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, SYMBOL)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, C.c_int, ptr,
                   C.c_double, ptr, C.c_int]
    fn.restype = C.c_int
    return fn


def _invoke(fn, modes, quad, real, imag, stride, drive, audio, rate=SR):
    return fn(_ptr(modes), len(modes), _ptr(quad), _ptr(real), _ptr(imag),
              stride, _ptr(drive), rate, _ptr(audio), len(audio))


def _gain_shape(count, stride):
    return (count,) if stride == 0 else (count, stride)


def _quad_value(quad, mode):
    return 0.0 if quad is None else quad[mode]


def _case(stride=0):
    modes = np.array([[1000.0, 0.20, 1.0, 7.0],
                      [2500.0, 0.12, 0.8, -3.0]])
    drive = np.zeros((2, N))
    drive[0, 0] = 1.0
    drive[1, 17] = -0.4
    drive[0, 100:200] = 0.02 * np.sin(np.arange(100) * 0.13)
    quad = np.array([0.01, -0.02])
    shape = _gain_shape(2, stride)
    real = np.linspace(1.2, 0.4, int(np.prod(shape))).reshape(shape)
    imag = np.linspace(0.3, -0.1, int(np.prod(shape))).reshape(shape)
    if stride:
        for values in (real, imag):
            values *= 0.7 + 0.3 * np.cos(np.arange(N) * 0.031)
    return modes, quad, real, imag, stride, drive


def _gain(values, fallback, mode, sample, stride):
    if values is None:
        return fallback
    return values[mode] if stride == 0 else values[mode, sample]


def _reference(modes, quad, real, imag, stride, drive, audio, rate=SR):
    out = audio.copy()
    for mode, row in enumerate(modes):
        omega = 2.0 * math.pi * row[0]
        gamma = math.log(1000.0) / row[1]
        angle = omega / rate
        radius = math.exp(-gamma / rate)
        pole = complex(radius * math.cos(angle), radius * math.sin(angle))
        zeta = gamma / omega
        state = 0j
        for i in range(len(audio)):
            state = pole * state + drive[mode, i]
            velocity = state.real - zeta * state.imag
            accel_over_omega = (
                -2.0 * zeta * state.real
                - (1.0 - zeta * zeta) * state.imag)
            gr = _gain(real, row[3], mode, i, stride)
            gi = _gain(imag, _quad_value(quad, mode), mode, i, stride)
            out[i] += gr * velocity + gi * accel_over_omega
    return out


@pytest.mark.parametrize("stride", [0, N], ids=["static", "moving"])
def test_tracks_match_python_reference_and_repeat(native_lib, stride):
    args = _case(stride)
    first, second = np.zeros(N), np.zeros(N)
    expected = _reference(*args, first)
    fn = _bind(native_lib)
    assert _invoke(fn, *args, first) == 0
    assert _invoke(fn, *args, second) == 0
    np.testing.assert_allclose(first, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(first, second)


def test_zero_drive_after_impulse_matches_analytic_free_decay(native_lib):
    modes = np.array([[1000.0, 0.20, 1.0, 99.0]])
    drive = np.zeros((1, N))
    drive[0, 0] = 1.0
    real, imag = np.ones(1), np.zeros(1)
    audio = np.zeros(N)
    assert _invoke(_bind(native_lib), modes, None, real, imag, 0,
                   drive, audio) == 0
    omega = 2.0 * math.pi * modes[0, 0]
    gamma = math.log(1000.0) / modes[0, 1]
    zeta = gamma / omega
    angle = omega / SR
    radius = math.exp(-gamma / SR)
    phase = math.atan(zeta)
    scale = math.hypot(1.0, zeta)
    index = np.arange(N)
    expected = radius ** index * scale * np.cos(index * angle + phase)
    np.testing.assert_allclose(audio, expected, rtol=1e-11, atol=1e-13)


def test_zero_drive_preserves_additive_audio(native_lib):
    modes, quad, real, imag, stride, drive = _case(N)
    drive.fill(0.0)
    audio = np.linspace(-0.2, 0.3, N)
    expected = audio.copy()
    assert _invoke(_bind(native_lib), modes, quad, real, imag, stride,
                   drive, audio) == 0
    np.testing.assert_array_equal(audio, expected)


def test_zero_modes_preserve_additive_audio(native_lib):
    audio = np.full(N, 0.25)
    assert _invoke(_bind(native_lib), np.empty((0, 4)), None, None,
                   None, 0, None, audio) == 0
    np.testing.assert_array_equal(audio, np.full(N, 0.25))


def _copy_array(value):
    return value.copy() if isinstance(value, np.ndarray) else None


def test_export_adds_without_clearing_or_mutating_inputs(native_lib):
    args = _case(N)
    copies = [_copy_array(value) for value in args]
    base, delta = np.full(N, 0.25), np.zeros(N)
    assert _invoke(_bind(native_lib), *args, delta) == 0
    assert _invoke(_bind(native_lib), *args, base) == 0
    np.testing.assert_allclose(base, 0.25 + delta, rtol=0, atol=1e-15)
    for value, before in zip(args, copies):
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, before)


@pytest.mark.parametrize("stride", [0, N], ids=["static", "moving"])
def test_prefix_is_causal(native_lib, stride):
    modes, quad, full_real, full_imag, _, drive = _case(stride)
    short, full = np.zeros(137), np.zeros(N)
    fn = _bind(native_lib)
    real, imag = full_real, full_imag
    if stride:
        real, imag = real[:, :137], imag[:, :137]
    short_stride = 137 if stride else 0
    assert _invoke(fn, modes, quad, real, imag, short_stride, drive[:, :137],
                   short) == 0
    assert _invoke(fn, modes, quad, full_real, full_imag, stride,
                   drive, full) == 0
    np.testing.assert_array_equal(short, full[:137])


@pytest.mark.parametrize("real,imag", [
    (None, None), (None, "listener"), ("listener", None),
], ids=["bank", "bank-real", "bank-imag"])
def test_missing_listener_components_fall_back_to_quad(native_lib, real, imag):
    modes, quad, listener_real, listener_imag, _, drive = _case()
    real = None if real is None else listener_real
    imag = None if imag is None else listener_imag
    audio = np.zeros(N)
    expected = _reference(modes, quad, real, imag, 0, drive, audio)
    assert _invoke(_bind(native_lib), modes, quad, real, imag, 0,
                   drive, audio) == 0
    np.testing.assert_allclose(audio, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("field", ["modes", "quad", "real", "imag", "drive"])
def test_nonfinite_inputs_leave_audio_unchanged(native_lib, field):
    args = list(_case(N))
    index = {"modes": 0, "quad": 1, "real": 2, "imag": 3, "drive": 5}[field]
    args[index].flat[0] = np.nan
    audio = np.full(N, 0.25)
    assert _invoke(_bind(native_lib), *args, audio) == -2
    np.testing.assert_array_equal(audio, np.full(N, 0.25))


@pytest.mark.parametrize("stride", [-1, 1, N - 1, N + 1])
def test_invalid_stride_has_no_writes(native_lib, stride):
    modes, quad, real, imag, _, drive = _case()
    audio = np.full(N, 0.25)
    assert _invoke(_bind(native_lib), modes, quad, real, imag, stride,
                   drive, audio) == -1
    np.testing.assert_array_equal(audio, np.full(N, 0.25))


@pytest.mark.parametrize("field,value", [
    ("frequency", 0.0), ("nyquist", 0.5 * SR),
    ("rt60", 0.0), ("mass", 0.0),
])
def test_invalid_mode_rows_have_no_writes(native_lib, field, value):
    modes, quad, real, imag, _, drive = _case()
    column = {"frequency": 0, "nyquist": 0, "rt60": 1, "mass": 2}[field]
    modes[0, column] = value
    audio = np.full(N, 0.25)
    assert _invoke(_bind(native_lib), modes, quad, real, imag, 0,
                   drive, audio) == -2
    np.testing.assert_array_equal(audio, np.full(N, 0.25))


def test_nonfinite_rendering_is_transactional(native_lib):
    modes = np.array([[1000.0, 0.2, 1.0, 1.0]])
    drive = np.full((1, N), 1e308)
    real = np.full(N, 1e308)
    audio = np.full(N, 0.25)
    assert _invoke(_bind(native_lib), modes, None, real, None, N,
                   drive, audio) == -2
    np.testing.assert_array_equal(audio, np.full(N, 0.25))


def test_renderer_binds_optional_continuous_abi():
    from sensetwin.sensors.audio.pbr_engine.render.renderer import (
        _bind_continuous_export,
    )

    fn = SimpleNamespace()
    library = SimpleNamespace(**{SYMBOL: fn})
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    _bind_continuous_export(library, arr, C.POINTER(C.c_double))
    assert len(fn.argtypes) == 10
    assert fn.restype is C.c_int
    _bind_continuous_export(SimpleNamespace(), arr, C.POINTER(C.c_double))

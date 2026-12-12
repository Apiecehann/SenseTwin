"""Focused parity and validation tests for pulse-only impact preparation."""
from __future__ import annotations

import ctypes as C

import numpy as np
import pytest

from test_native_parity import SR, native_lib

PULSE_SYMBOL = "sdt_pbr_render_principled_prepare_impact_pulses"
IMPACT_SYMBOL = "sdt_pbr_render_principled_impacts_quad"


def _bind(lib, symbol):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, symbol)
    fn.restype = C.c_int
    return fn


def _bind_pulses(lib):
    fn = _bind(lib, PULSE_SYMBOL)
    ptr = C.POINTER(C.c_double)
    fn.argtypes = [ptr, C.c_int, C.c_double, ptr, ptr, C.c_int, C.c_int]
    return fn


def _bind_impacts(lib):
    fn = _bind(lib, IMPACT_SYMBOL)
    ptr = C.POINTER(C.c_double)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, C.c_int, ptr, ptr,
                   ptr, C.c_int, ptr, C.c_double, ptr, ptr, ptr, ptr,
                   ptr, C.c_int, C.c_int]
    return fn


def _ptr(values):
    if values is None:
        return C.POINTER(C.c_double)()
    return values.ctypes.data_as(C.POINTER(C.c_double))


def _invoke_pulses(fn, events, pulses, derivatives, n_samples=4096,
                   stride=512, rate=SR, n_events=None):
    if n_events is None:
        n_events = 0 if events is None else len(events)
    return fn(_ptr(events), n_events, rate, _ptr(pulses), _ptr(derivatives),
              stride, n_samples)


def _invoke_empty_impacts(fn, events, n_samples=4096, stride=512):
    count = len(events)
    audio = np.full(n_samples, 0.25)
    force = np.full(n_samples, 0.5)
    slope = np.full(n_samples, 0.75)
    pulses = np.full((count, stride), 0.125)
    derivatives = np.full((count, stride), 0.25)
    empty = np.empty((0, 4))
    code = fn(
        _ptr(empty), 0, None, None, _ptr(empty), 0, None, None,
        _ptr(events), count, _ptr(np.ones(n_samples)), SR,
        _ptr(audio), _ptr(force), _ptr(slope), _ptr(pulses),
        _ptr(derivatives), stride, n_samples,
    )
    return code, pulses, derivatives


def _events():
    return np.array([
        [0.0, 0.5, 0.1, 1.0e6, 0.0, 1.0e-4],
        [0.01013, 0.8, 0.2, 2.0e6, 0.1, 2.0e-4],
        [0.05007, 0.3, 0.05, 5.0e5, 0.0, 5.0e-5],
        [0.02003, 1.2, 0.4, 4.0e6, 0.2, 3.0e-4],
        [0.08499, 0.6, 0.15, 1.5e6, 0.05, 1.5e-4],
    ])


@pytest.mark.parametrize("count", [1, 5], ids=["single", "multiple"])
def test_pulse_only_matches_empty_bank_impacts_exactly(native_lib, count):
    events = _events()[:count]
    expected = _invoke_empty_impacts(_bind_impacts(native_lib), events)
    pulses = np.full((count, 512), np.nan)
    derivatives = np.full((count, 512), np.nan)
    code = _invoke_pulses(_bind_pulses(native_lib), events,
                          pulses, derivatives)
    assert code == expected[0] == 0
    np.testing.assert_array_equal(pulses, expected[1])
    np.testing.assert_array_equal(derivatives, expected[2])


def test_zero_events_allow_null_inputs_and_outputs(native_lib):
    fn = _bind_pulses(native_lib)
    assert _invoke_pulses(fn, None, None, None, stride=0) == 0
    pulses = np.empty((0, 512))
    derivatives = np.empty((0, 512))
    assert _invoke_pulses(fn, pulses, pulses, derivatives) == 0


@pytest.mark.parametrize("field,value,code", [
    ("events", None, -1),
    ("pulses", None, -1),
    ("derivatives", None, -1),
    ("n_events", -1, -1),
    ("n_samples", 0, -1),
    ("stride", 0, -1),
    ("stride", 96, -1),
    ("rate", 0.0, -1),
    ("rate", np.nan, -1),
    ("rate", 1.0e7 + 1.0, -1),
], ids=["null-events", "null-pulses", "null-derivatives", "negative-count",
        "zero-samples", "zero-stride", "short-stride", "zero-rate",
        "nan-rate", "excessive-rate"])
def test_invalid_arguments_are_transactional(native_lib, field, value, code):
    events = _events()[:1].copy()
    pulses = np.full((1, 512), 0.25)
    derivatives = np.full((1, 512), 0.5)
    options = {"events": events, "pulses": pulses,
               "derivatives": derivatives, "n_events": 1, field: value}
    result = _invoke_pulses(_bind_pulses(native_lib), **options)
    assert result == code
    np.testing.assert_array_equal(pulses, 0.25)
    np.testing.assert_array_equal(derivatives, 0.5)


@pytest.mark.parametrize("column,value,code", [
    (0, -0.1, -2),
    (0, 4096.0 / SR, -2),
    (0, np.nan, -2),
    (0, np.inf, -2),
    (1, 0.0, -3),
    (2, 0.0, -3),
    (3, 0.0, -3),
    (4, -0.1, -3),
    (5, 0.0, -3),
    (1, 1.0e308, -3),
], ids=["negative-time", "past-final", "nan-time", "infinite-time",
        "zero-velocity", "zero-mass", "zero-stiffness", "negative-loss",
        "zero-duration", "overflow"])
def test_invalid_later_event_leaves_all_outputs_untouched(
        native_lib, column, value, code):
    events = _events()
    events[-1, column] = value
    pulses = np.full((len(events), 512), 0.25)
    derivatives = np.full((len(events), 512), 0.5)
    result = _invoke_pulses(_bind_pulses(native_lib), events,
                            pulses, derivatives)
    assert result == code
    np.testing.assert_array_equal(pulses, 0.25)
    np.testing.assert_array_equal(derivatives, 0.5)

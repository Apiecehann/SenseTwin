"""Single-pass native forced-summary checkpoint ABI tests."""
from __future__ import annotations

import ctypes as C

import numpy as np
import pytest

from test_native_forced import (
    _arrays, _bind_energy, _case, _invoke_energy, _outputs, _ptr,
)
from test_native_forced_summary import _bind_summary
from test_native_forced_summary import _invoke_summary as _invoke_old_summary
from test_native_parity import SR, native_lib

CHECKPOINT_SYMBOL = (
    "sdt_pbr_render_principled_modal_energy_forced_summary_checkpoints"
)


def _bind_checkpoints(lib):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, CHECKPOINT_SYMBOL)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr, ptr, ptr,
                   C.c_double, ptr, C.c_int, C.POINTER(C.c_int),
                   C.c_int, ptr]
    fn.restype = C.c_int
    return fn


def _int_ptr(values):
    if values is None:
        return C.POINTER(C.c_int)()
    return values.ctypes.data_as(C.POINTER(C.c_int))


def _checkpoint_count(boundaries, requested):
    if requested is not None:
        return requested
    return 0 if boundaries is None else len(boundaries)


def _invoke(fn, args, allowance, summary, checkpoints, work,
            n_samples=None, n_checkpoints=None):
    arrays = _arrays([*args, allowance, summary])
    if n_samples is None:
        n_samples = arrays[5].shape[1]
    boundaries = None if checkpoints is None else np.ascontiguousarray(
        checkpoints, dtype=np.int32)
    work_array = _arrays([work])[0]
    count = _checkpoint_count(boundaries, n_checkpoints)
    return fn(
        _ptr(arrays[0]), len(arrays[0]), _ptr(arrays[1]), _ptr(arrays[2]),
        _ptr(arrays[3]), _ptr(arrays[4]), _ptr(arrays[5]), _ptr(arrays[6]),
        SR, _ptr(arrays[7]), n_samples, _int_ptr(boundaries),
        count, _ptr(work_array),
    )


def _synthetic_case(n=96):
    base = _case(n=n)
    second = _case(ratio=0.2, n=n)
    modes = np.vstack((base[0], second[0]))
    forcing = np.vstack((base[5], second[5] * -0.3))
    return (modes, np.array([0.03, -0.02]), base[2], base[3],
            np.array([0.3, 0.1]), forcing)


def _full_energy(lib, args):
    outputs = _outputs(args[5].shape[1])
    assert _invoke_energy(_bind_energy(lib), *args, outputs) == 0
    return outputs


def test_checkpoints_match_full_work_and_summary_parity(native_lib):
    args = _synthetic_case()
    n = args[5].shape[1]
    boundaries = [0, 0, 1, 17, 17, 31, n - 1, n, n]
    allowance = np.linspace(0.001, 0.01, n)
    outputs = _full_energy(native_lib, args)
    summary = np.full(10, np.nan)
    work = np.full(len(boundaries), np.nan)
    fn = _bind_checkpoints(native_lib)
    assert _invoke(fn, args, allowance, summary, boundaries, work) == 0
    old_summary = np.full(10, np.nan)
    assert _invoke_old_summary(_bind_summary(native_lib), args, allowance,
                               old_summary) == 0
    np.testing.assert_array_equal(summary, old_summary)
    expected = [0.0 if boundary == 0 else outputs["work"][boundary - 1]
                for boundary in boundaries]
    np.testing.assert_array_equal(work, expected)
    assert np.any(work < 0.0)


@pytest.mark.parametrize("boundaries", [[0], [96], []],
                         ids=["initial", "final", "none"])
def test_checkpoint_boundary_extremes(native_lib, boundaries):
    args = _synthetic_case()
    outputs = _full_energy(native_lib, args)
    summary = np.full(10, np.nan)
    work = np.full(len(boundaries), np.nan)
    fn = _bind_checkpoints(native_lib)
    assert _invoke(fn, args, np.ones(96), summary, boundaries, work) == 0
    expected = [0.0 if boundary == 0 else outputs["work"][-1]
                for boundary in boundaries]
    np.testing.assert_array_equal(work, expected)


def test_zero_checkpoints_allow_null_buffers(native_lib):
    args = _synthetic_case()
    summary = np.full(10, np.nan)
    assert _invoke(_bind_checkpoints(native_lib), args, np.ones(96),
                   summary, None, None) == 0
    old_summary = np.full(10, np.nan)
    assert _invoke_old_summary(_bind_summary(native_lib), args, np.ones(96),
                               old_summary) == 0
    np.testing.assert_array_equal(summary, old_summary)


def test_empty_modes_record_zero_work(native_lib):
    args = (np.empty((0, 4)), None, None, None,
            np.empty(0), np.empty((0, 4)))
    summary = np.full(10, np.nan)
    work = np.full(4, np.nan)
    assert _invoke(_bind_checkpoints(native_lib), args, np.zeros(4),
                   summary, [0, 2, 4, 4], work) == 0
    expected_summary = np.zeros(10)
    expected_summary[-1] = 1.0
    np.testing.assert_array_equal(summary, expected_summary)
    np.testing.assert_array_equal(work, np.zeros(4))


def _sentinel_work(present):
    return np.full(2, 0.5) if present else None


def _assert_unchanged(summary, work):
    np.testing.assert_array_equal(summary, 0.25)
    if work is not None:
        np.testing.assert_array_equal(work, 0.5)


@pytest.mark.parametrize("boundaries,count,work_present,code,nan_forcing", [
    ([3, 2], None, True, -1, False),
    ([-1], None, True, -1, False),
    ([97], None, True, -1, False),
    (None, 1, True, -1, False),
    ([1], 1, False, -1, False),
    ([1], -1, True, -1, False),
    ([1], None, True, -2, True),
], ids=["unsorted", "negative", "past-final", "null-boundaries",
        "null-work", "negative-count", "nan-forcing"])
def test_checkpoint_rejections_are_transactional(
        native_lib, boundaries, count, work_present, code, nan_forcing):
    args = list(_synthetic_case())
    if nan_forcing:
        args[5][0, 0] = np.nan
    summary = np.full(10, 0.25)
    work = _sentinel_work(work_present)
    result = _invoke(_bind_checkpoints(native_lib), args, np.ones(96),
                     summary, boundaries, work, n_checkpoints=count)
    assert result == code
    _assert_unchanged(summary, work)


def test_nan_allowance_and_missing_outputs_are_transactional(native_lib):
    args = _synthetic_case()
    fn = _bind_checkpoints(native_lib)
    allowance = np.ones(96)
    allowance[3] = np.nan
    summary = np.full(10, 0.25)
    work = np.full(2, 0.5)
    assert _invoke(fn, args, allowance, summary, [0, 96], work) == -2
    assert _invoke(fn, args, np.ones(96), None, [0, 96], work) == -1
    np.testing.assert_array_equal(summary, 0.25)
    np.testing.assert_array_equal(work, 0.5)


def test_zero_samples_are_rejected_without_writes(native_lib):
    args = _synthetic_case(n=4)
    summary = np.full(10, 0.25)
    work = np.full(2, 0.5)
    result = _invoke(_bind_checkpoints(native_lib), args, np.ones(4),
                     summary, [0, 0], work, n_samples=0)
    assert result == -1
    np.testing.assert_array_equal(summary, 0.25)
    np.testing.assert_array_equal(work, 0.5)

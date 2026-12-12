"""Focused native tests for the fixed-size forced-energy summary export."""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_native_forced import (
    KEYS, _arrays, _bind_energy, _case, _invoke_energy, _outputs, _ptr,
)
from test_native_parity import SR, native_lib

SUMMARY_SYMBOL = "sdt_pbr_render_principled_modal_energy_forced_summary"
BANK_DIR = Path(os.environ.get(
    "PBR_REAL_BANK_DIR",
    r"C:\temp\SenseTwin\object-energy-acceptance\balanced-diagnosis",
))


def _bind_summary(lib):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, SUMMARY_SYMBOL)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr, ptr, ptr,
                   C.c_double, ptr, C.c_int]
    fn.restype = C.c_int
    return fn


def _invoke_summary(fn, args, allowance, summary, rate=SR, n_samples=None):
    arrays = _arrays([*args, allowance, summary])
    if n_samples is None:
        n_samples = arrays[5].shape[1]
    return fn(_ptr(arrays[0]), len(arrays[0]), _ptr(arrays[1]),
              _ptr(arrays[2]), _ptr(arrays[3]), _ptr(arrays[4]),
              _ptr(arrays[5]), _ptr(arrays[6]), rate,
              _ptr(arrays[7]), n_samples)


def _expected_summary(outputs, allowance):
    eligible = (outputs["work"] > allowance) & (allowance > 0.0)
    ratio = np.max(outputs["work"][eligible] / allowance[eligible],
                   initial=1.0)
    return np.array([
        outputs["energy"][-1], outputs["work"][-1],
        outputs["radiated"][-1], outputs["loss"][-1],
        np.max(np.abs(outputs["residual"]), initial=0.0),
        np.max(np.abs(outputs["energy"]), initial=0.0),
        np.max(np.abs(outputs["work"]), initial=0.0),
        np.max(np.abs(outputs["radiated"]), initial=0.0),
        np.max(np.abs(outputs["loss"]), initial=0.0), ratio,
    ])


@pytest.mark.parametrize("ratio", [0.01, 1.0, 2.0],
                         ids=["underdamped", "critical", "overdamped"])
def test_summary_matches_full_forced_energy(native_lib, ratio):
    args = _case(ratio)
    n = args[5].shape[1]
    outputs = _outputs(n)
    assert _invoke_energy(_bind_energy(native_lib), *args, outputs) == 0
    allowance = np.full(n, max(abs(outputs["work"][-1]), 1e-12) * 0.5)
    summary = np.full(10, np.nan)
    assert _invoke_summary(_bind_summary(native_lib), args,
                           allowance, summary) == 0
    np.testing.assert_array_equal(
        summary, _expected_summary(outputs, allowance))


def test_summary_drive_scaling_and_residual(native_lib):
    base = _case()
    args = (*base[:2], None, None, *base[4:])
    n = args[5].shape[1]
    outputs = _outputs(n)
    assert _invoke_energy(_bind_energy(native_lib), *args, outputs) == 0
    max_work = np.max(np.abs(outputs["work"]))
    allowance = np.full(n, max_work * 0.1)
    summary = np.zeros(10)
    scaled = (*args[:5], args[5] * 0.5)
    assert _invoke_summary(_bind_summary(native_lib), args,
                           allowance, summary) == 0
    scaled_summary = np.zeros(10)
    assert _invoke_summary(_bind_summary(native_lib), scaled,
                           allowance, scaled_summary) == 0
    np.testing.assert_allclose(scaled_summary, summary * 0.25,
                               rtol=2e-15, atol=0.0)
    scale = max(float(np.max(np.abs(outputs[key]))) for key in KEYS)
    assert summary[4] <= 5e-12 * scale
    assert summary[9] > 1.0


def _real_bank_case():
    if not (BANK_DIR / "failing_audit.npz").is_file():
        pytest.skip("saved real forced-energy bank is unavailable")
    with np.load(BANK_DIR / "failing_audit.npz") as saved:
        data = {key: saved[key] for key in saved.files}
    details = json.loads((BANK_DIR / "balance_details.json").read_text())
    rows = details["bank"]["mode_details"]
    modes = np.array([[row["frequency_hz"], row["rt60_s"],
                       row["mass_kg"], row["radiation_gain_real"]]
                      for row in rows])
    quad = np.array([row["radiation_gain_imag"] for row in rows])
    radiation = np.array([row["radiation_resistance"] for row in rows])
    n = int(data["n_samples"])
    start = int(data["start"])
    drive = np.zeros((len(rows), n))
    drive[:, start:start + data["drive"].shape[1]] = data["drive"]
    return (modes, quad, None, None, radiation, drive), data


def test_summary_matches_saved_real_bank_and_scaling(native_lib):
    args, saved = _real_bank_case()
    n = args[5].shape[1]
    outputs = _outputs(n)
    assert _invoke_energy(_bind_energy(native_lib), *args, outputs) == 0
    assert saved["drive"].shape == (3, 59279)
    assert int(saved["start"]) == 681601
    assert np.max(np.abs(saved["residual"])) > 0.0
    allowance = np.full(n, 1e-8)
    summary = np.zeros(10)
    assert _invoke_summary(_bind_summary(native_lib), args,
                           allowance, summary) == 0
    np.testing.assert_array_equal(
        summary, _expected_summary(outputs, allowance))
    scaled = (*args[:5], args[5] * 0.5)
    scaled_summary = np.zeros(10)
    assert _invoke_summary(_bind_summary(native_lib), scaled,
                           allowance, scaled_summary) == 0
    np.testing.assert_allclose(scaled_summary, summary * 0.25,
                               rtol=2e-15, atol=0.0)


def test_summary_validation_is_transactional(native_lib):
    args = list(_case())
    fn = _bind_summary(native_lib)
    allowance = np.ones(args[5].shape[1])
    summary = np.full(10, 0.25)
    allowance[3] = np.nan
    assert _invoke_summary(fn, args, allowance, summary) == -2
    np.testing.assert_array_equal(summary, 0.25)
    allowance[3] = 1.0
    args[5][0, 0] = np.nan
    assert _invoke_summary(fn, args, allowance, summary) == -2
    np.testing.assert_array_equal(summary, 0.25)
    args[5][0, 0] = 1e308
    assert _invoke_summary(fn, args, allowance, summary) == -2
    np.testing.assert_array_equal(summary, 0.25)
    args[5][0, 0] = 0.5
    args[4][0] = 1e9
    assert _invoke_summary(fn, args, allowance, summary) == -2
    np.testing.assert_array_equal(summary, 0.25)


def test_summary_rejects_missing_buffers_and_empty_sample_axis(native_lib):
    args = _case()
    fn = _bind_summary(native_lib)
    summary = np.full(10, 0.25)
    allowance = np.ones(args[5].shape[1])
    assert _invoke_summary(fn, args, None, summary) == -1
    assert _invoke_summary(fn, args, allowance, None) == -1
    assert _invoke_summary(fn, args, allowance, summary, n_samples=0) == -1
    np.testing.assert_array_equal(summary, 0.25)


def test_summary_empty_mode_bank(native_lib):
    args = (np.empty((0, 4)), None, None, None,
            np.empty(0), np.empty((0, 4)))
    outputs = _outputs(4)
    assert _invoke_energy(_bind_energy(native_lib), *args, outputs) == 0
    summary = np.full(10, np.nan)
    assert _invoke_summary(_bind_summary(native_lib), args,
                           np.zeros(4), summary) == 0
    np.testing.assert_array_equal(summary, _expected_summary(outputs,
                                                            np.zeros(4)))

"""Focused coverage for the SDT-free native modal energy ledger."""
from __future__ import annotations

import ctypes as C
import math

import numpy as np
import pytest

from test_native_parity import SR, native_lib

SYMBOL = "sdt_pbr_render_principled_modal_energy"
N = 512
KEYS = ("energy", "work", "radiated", "loss", "residual")


def _ptr(values):
    if values is None:
        return C.POINTER(C.c_double)()
    return values.ctypes.data_as(C.POINTER(C.c_double))


def _bind(lib):
    ptr = C.POINTER(C.c_double)
    fn = getattr(lib, SYMBOL)
    fn.argtypes = [ptr, C.c_int, ptr, ptr, ptr, C.c_double,
                   ptr, ptr, ptr, ptr, ptr, C.c_int]
    fn.restype = C.c_int
    return fn


def _outputs(n=N, fill=0.0):
    values = np.full((5, n), fill, dtype=np.float64)
    return dict(zip(KEYS, values))


def _invoke(fn, modes, quad, radiation, drive, outputs, rate=SR):
    inputs = [None if value is None else np.ascontiguousarray(
        value, dtype=np.float64) for value in (modes, quad, radiation, drive)]
    buffers = [None if outputs[key] is None else np.ascontiguousarray(
        outputs[key], dtype=np.float64) for key in KEYS]
    modes, quad, radiation, drive = inputs
    args = [_ptr(modes), len(modes), _ptr(quad), _ptr(radiation),
            _ptr(drive), rate]
    args.extend(_ptr(values) for values in buffers)
    return fn(*args, len(outputs["loss"]))


def _mode(rt60=0.2, mass=2.0, frequency=1000.0, gain=7.0):
    return np.array([[frequency, rt60, mass, gain]], dtype=np.float64)


def _resistance(modes, fraction=0.3):
    gamma = math.log(1000.0) / modes[:, 1]
    return fraction * 2.0 * modes[:, 2] * gamma


def _impulse(n=N):
    drive = np.zeros((1, n))
    drive[0, 0] = 1.0
    return drive


def _case(n=N):
    modes = np.array([[1000.0, 0.20, 2.0, 7.0],
                      [2500.0, 0.12, 0.8, -3.0]])
    drive = np.zeros((2, n))
    drive[0, 0] = 1.0
    drive[1, 17] = -0.4
    drive[0, 100:200] = 0.02 * np.sin(np.arange(100) * 0.13)
    return modes, np.array([0.01, -0.02]), _resistance(modes), drive


def _assert_balance(outputs):
    energy = outputs["energy"]
    expected = (energy - outputs["work"] + outputs["radiated"]
                + outputs["loss"])
    np.testing.assert_allclose(outputs["residual"], expected,
                               rtol=0.0, atol=1e-15)


def _direct_states(modes):
    return [0j for _ in modes]


def _reference_outputs(n):
    return {key: np.zeros(n) for key in KEYS}


def _store_reference(outputs, sample, values):
    for key, value in zip(KEYS[:4], values):
        outputs[key][sample] = value


def _direct_reference(modes, quad, radiation, drive, rate=SR):
    outputs = _reference_outputs(drive.shape[1])
    states = _direct_states(modes)
    work = radiated = loss = 0.0
    for i in range(drive.shape[1]):
        energy = input_work = radiated_power = loss_power = 0.0
        for j, row in enumerate(modes):
            omega = 2.0 * math.pi * row[0]
            gamma = math.log(1000.0) / row[1]
            zeta = gamma / omega
            angle = omega / rate
            pole = complex(math.exp(-gamma / rate) * math.cos(angle),
                           math.exp(-gamma / rate) * math.sin(angle))
            previous = states[j].real - zeta * states[j].imag
            states[j] = pole * states[j] + drive[j, i]
            q = states[j].imag
            v = states[j].real - zeta * q
            energy += 0.5 * row[2] * (v * v + q * q)
            input_work += row[2] * drive[j, i].real * 0.5 * (previous + v)
            radiated_power += radiation[j] * v * v
            loss_power += (2.0 * row[2] * gamma - radiation[j]) * v * v
        work += input_work
        radiated += radiated_power / rate
        loss += loss_power / rate
        values = (energy, work, radiated, loss)
        _store_reference(outputs, i, values)
        outputs["residual"][i] = energy - work + radiated + loss
    return outputs


def test_direct_increment_ledger_matches_independent_reference(native_lib):
    args = _case()
    outputs = _outputs()
    expected = _direct_reference(*args)
    assert _invoke(_bind(native_lib), *args, outputs) == 0
    for key in KEYS:
        np.testing.assert_allclose(outputs[key], expected[key],
                                   rtol=2e-13, atol=2e-15)


def test_undamped_energy_conservation(native_lib):
    modes = _mode(rt60=1.0e300)
    outputs = _outputs()
    assert _invoke(_bind(native_lib), modes, None, [0.0], _impulse(),
                   outputs) == 0
    np.testing.assert_allclose(outputs["energy"], 1.0,
                               rtol=0.0, atol=5e-14)
    np.testing.assert_allclose(outputs["work"], outputs["energy"],
                               rtol=0.0, atol=5e-14)
    np.testing.assert_array_equal(outputs["radiated"], 0.0)
    np.testing.assert_allclose(outputs["loss"], 0.0, rtol=0.0, atol=1e-300)
    _assert_balance(outputs)


def test_radiation_and_nonradiative_loss_split(native_lib):
    modes = _mode()
    radiation = _resistance(modes, fraction=0.3)
    outputs = _outputs()
    assert _invoke(_bind(native_lib), modes, None, radiation, _impulse(),
                   outputs) == 0
    total_loss = outputs["radiated"][-1] + outputs["loss"][-1]
    assert total_loss > 0.0
    assert outputs["radiated"][-1] / total_loss == pytest.approx(0.3)
    np.testing.assert_allclose(outputs["energy"][-1] + total_loss,
                               outputs["energy"][0], rtol=0.0, atol=2e-3)
    _assert_balance(outputs)


def test_free_decay_is_monotonic(native_lib):
    modes = _mode()
    outputs = _outputs()
    assert _invoke(_bind(native_lib), modes, None, [0.0], _impulse(),
                   outputs) == 0
    assert np.all(np.diff(outputs["energy"]) <= 2e-15)
    assert np.all(np.diff(outputs["loss"]) >= -2e-15)
    np.testing.assert_array_equal(outputs["radiated"], 0.0)
    _assert_balance(outputs)


def test_signed_drive_changes_signed_input_work(native_lib):
    modes = _mode(rt60=1.0e300)
    drive = _impulse()
    drive[0, 1] = -0.25
    drive[0, 5] = -0.50
    outputs = _outputs()
    assert _invoke(_bind(native_lib), modes, None, [0.0], drive,
                   outputs) == 0
    assert outputs["work"][0] > outputs["work"][1]
    assert outputs["work"][4] > outputs["work"][5]
    assert np.max(np.abs(outputs["residual"])) > 1e-6
    _assert_balance(outputs)


def test_prefix_causality_and_repeatability(native_lib):
    args = _case()
    full, short, repeat = _outputs(), _outputs(137), _outputs()
    fn = _bind(native_lib)
    assert _invoke(fn, *args, full) == 0
    prefix = (args[0], args[1], args[2], args[3][:, :137])
    assert _invoke(fn, *prefix, short) == 0
    assert _invoke(fn, *args, repeat) == 0
    for key in KEYS:
        np.testing.assert_array_equal(short[key], full[key][:137])
        np.testing.assert_array_equal(repeat[key], full[key])


def test_radiation_gains_do_not_change_energy(native_lib):
    modes, quad, radiation, drive = _case()
    first, second = _outputs(), _outputs()
    changed = modes.copy()
    changed[:, 3] *= -13.0
    fn = _bind(native_lib)
    assert _invoke(fn, modes, quad, radiation, drive, first) == 0
    assert _invoke(fn, changed, -quad, radiation, drive, second) == 0
    for key in KEYS:
        np.testing.assert_array_equal(first[key], second[key])


@pytest.mark.parametrize("field", ["modes", "quad", "radiation", "drive"])
def test_nonfinite_inputs_have_no_writes(native_lib, field):
    args = list(_case())
    index = {"modes": 0, "quad": 1, "radiation": 2, "drive": 3}[field]
    args[index].flat[0] = np.nan
    outputs = _outputs(fill=0.25)
    assert _invoke(_bind(native_lib), *args, outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)


@pytest.mark.parametrize("field,value", [
    ("frequency", 0.0), ("nyquist", 0.5 * SR), ("rt60", 0.0),
    ("mass", 0.0), ("negative_radiation", -1.0), ("excess_radiation", 1e9),
])
def test_invalid_mode_or_resistance_has_no_writes(native_lib, field, value):
    modes = _mode()
    radiation = _resistance(modes)
    if field in ("frequency", "nyquist", "rt60", "mass"):
        column = {"frequency": 0, "nyquist": 0, "rt60": 1, "mass": 2}
        modes[0, column[field]] = value
    else:
        radiation[0] = value
    outputs = _outputs(fill=0.25)
    assert _invoke(_bind(native_lib), modes, None, radiation, _impulse(),
                   outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)


def test_invalid_rate_and_null_output_have_no_writes(native_lib):
    modes = _mode()
    outputs = _outputs(fill=0.25)
    fn = _bind(native_lib)
    assert _invoke(fn, modes, None, [0.0], _impulse(), outputs, rate=0.0) == -1
    missing = dict(outputs)
    missing["energy"] = None
    assert _invoke(fn, modes, None, [0.0], _impulse(), missing) == -1
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)


def test_nonfinite_rendering_is_transactional(native_lib):
    modes = _mode(rt60=1.0e300)
    drive = np.full((1, N), 1.0e308)
    outputs = _outputs(fill=0.25)
    assert _invoke(_bind(native_lib), modes, None, [0.0], drive,
                   outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)


def test_empty_bank_writes_zero_ledger(native_lib):
    outputs = _outputs(fill=0.25)
    assert _invoke(_bind(native_lib), np.empty((0, 4)), None, None, None,
                   outputs) == 0
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.0)

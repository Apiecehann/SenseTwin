"""Shared CPU trajectory checked against native FORCED_ENERGY prefixes."""
import _ctypes
import ctypes
from pathlib import Path
import subprocess

import numpy as np
import pytest

from lugre_oracle import _compiler
from test_native_forced import _invoke_energy, _mode
from test_native_modal_energy import _outputs
from test_native_parity import SR, native_lib


@pytest.fixture(scope="module")
def measure(tmp_path_factory):
    build = tmp_path_factory.mktemp("shared")
    source = Path(__file__).with_name("shared_work.cpp")
    native = source.parents[3] / "sensetwin/sensors/audio/pbr_engine/native"
    subprocess.run([
        _compiler(), "/nologo", "/LD", "/EHsc", "/std:c++17",
        f"/I{native}", str(source), "/Feshared.dll",
    ], cwd=build, check=True)
    lib = ctypes.CDLL(str(build / "shared.dll"))
    function = lib.measure_shared
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    function.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] + [array] * 6
    try:
        yield function
    finally:
        _ctypes.FreeLibrary(lib._handle)


MODES = np.vstack([_mode(), _mode(1., 400., .8), _mode(2., 700., 1.4)])
RADIATION = np.array([40., 10., 8.])
REST = np.zeros((2, 3))
MOVING = np.array([[1e-6, -2e-6, 1e-6], [.2, -.3, .4]])
DRIVE = np.sin(np.arange(288).reshape(3, 96) * .13)


def _run(measure, forces, initial=REST, rate=SR):
    inputs = np.ascontiguousarray(forces, dtype=np.float64)
    count, modes, samples = inputs.shape
    rows = np.empty((5 + count, samples))
    final = np.empty_like(initial)
    assert measure(count, modes, samples, rate, MODES, RADIATION,
                   initial, inputs, rows, final) == 0
    omega = 2 * np.pi * MODES[:, 0]
    opening = .5 * MODES[:, 2] @ (
        initial[1] ** 2 + (omega * initial[0]) ** 2)
    balance = rows[0] - opening + rows[2] + rows[3]
    work = rows[5:].sum(axis=0)
    scale = max(opening, np.abs(rows).max())
    assert np.max(np.abs(rows[4])) <= 2e-11 * scale
    np.testing.assert_allclose(balance, work, atol=2e-11 * scale, rtol=0)
    np.testing.assert_allclose(rows[1], work, atol=1e-13 * scale, rtol=0)
    return rows, final


def test_native_prefixes(measure, native_lib):
    forces = [DRIVE, DRIVE[:, ::-1] * 1.5]
    rows, _ = _run(measure, forces, MOVING)
    expected = _outputs(DRIVE.shape[1])
    accel = np.sum(forces, axis=0) / MODES[:, 2, None]
    assert _invoke_energy(native_lib, MODES, None, *MOVING,
                          RADIATION, accel, expected) == 0
    np.testing.assert_allclose(rows[:5], list(expected.values()),
                               rtol=1e-11, atol=1e-15)


def test_source_work_uses_common_displacement(measure):
    forces = np.array([[1., 2., 3.], [-3., 4., -2.]])
    rows, final = _run(measure, forces[:, :, None], MOVING)
    expected = forces @ (final[0] - MOVING[0])
    assert expected[0] > 0 > expected[1]
    np.testing.assert_allclose(rows[5:, 0], expected, rtol=2e-15)


def test_aligned(measure):
    single, _ = _run(measure, [DRIVE])
    both, _ = _run(measure, [DRIVE, DRIVE])
    assert single[0].max() > 0
    np.testing.assert_allclose(both[:4], 4 * single[:4])
    np.testing.assert_allclose(both[5], 2 * single[5])
    np.testing.assert_array_equal(both[5], both[6])


def test_cancellation(measure):
    pair = [DRIVE, -DRIVE]
    rows, final = _run(measure, pair)
    assert not np.any(rows)
    assert not np.any(final)
    moving, end = _run(measure, pair, MOVING)
    free, free_end = _run(measure, np.empty((0, *DRIVE.shape)), MOVING)
    np.testing.assert_array_equal(moving[:5], free)
    np.testing.assert_array_equal(end, free_end)
    assert np.any(moving[5] > 0)
    np.testing.assert_array_equal(moving[5], -moving[6])


def test_grouping(measure):
    other = DRIVE[:, ::-1]
    full, end = _run(measure, [DRIVE, other, -.75 * DRIVE], MOVING)
    grouped, final = _run(measure, [DRIVE + other, -.75 * DRIVE], MOVING)
    np.testing.assert_array_equal(final, end)
    np.testing.assert_array_equal(full[:5], grouped[:5])
    np.testing.assert_array_equal(full[7], grouped[6])
    np.testing.assert_allclose(full[5] + full[6], grouped[5], atol=1e-17)


def test_silent_window(measure):
    forces = np.stack([DRIVE, DRIVE[:, ::-1]])
    forces[:, :, 24:72] = 0
    full, end = _run(measure, forces, MOVING)
    first, state = _run(measure, forces[:, :, :24], MOVING)
    gap, state = _run(measure, forces[:, :, 24:72], state)
    last, final = _run(measure, forces[:, :, 72:], state)
    assert gap[0, -1] < first[0, -1]
    assert gap[2, -1] > 0
    assert not np.any(gap[5:])
    np.testing.assert_array_equal(final, end)
    np.testing.assert_array_equal(last[0], full[0, 72:])
    total = last[1:] + (gap[1:, -1:] + first[1:, -1:])
    np.testing.assert_allclose(total, full[1:, 72:], atol=1e-15)


def test_smooth_drive_convergence(measure):
    def result(factor):
        time = np.arange(96 * factor) / (SR * factor)
        phase = 2 * np.pi * MODES[:, :1] * time
        forces = [np.sin(phase), np.cos(phase)]
        rows, _ = _run(measure, forces, rate=SR * factor)
        return rows[5:, -1]

    reference = result(32)
    errors = [np.linalg.norm(result(k) - reference) for k in (1, 2, 4)]
    assert errors[2] < .55 * errors[1] < .55 ** 2 * errors[0]

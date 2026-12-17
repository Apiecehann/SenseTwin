"""Analytic and fine-reference coverage for physical forced native banks."""
from __future__ import annotations

import ctypes as C
import math

import numpy as np
import pytest
from scipy.linalg import expm

from job_adapter import run_job
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind
from test_native_modal_energy import KEYS, _outputs, _store_reference
from test_native_parity import SR, native_lib

N = 96
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(12)


def _arrays(values):
    return [None if value is None else np.ascontiguousarray(
        value, dtype=np.float64) for value in values]


def _invoke_energy(lib, modes, quad, initial_q, initial_v, radiation,
                   forcing, outputs, rate=SR):
    fields = dict(
        modes=modes, n_modes=len(modes), quad=quad,
        initial_q=initial_q, initial_v=initial_v,
        radiation_resistance=radiation, forcing_tracks=forcing,
        out_energy=outputs["energy"], out_input_work=outputs["work"],
        out_radiated_energy=outputs["radiated"],
        out_nonradiative_loss=outputs["loss"],
        out_balance_residual=outputs["residual"],
        n_samples=forcing.shape[1])
    return run_job(lib, PbrJobKind.FORCED_ENERGY, sample_rate=rate, **fields)


def _invoke_audio(lib, modes, quad, initial_q, initial_v, real, imag, stride,
                   forcing, audio, rate=SR):
    final_q, final_v = np.zeros(len(modes)), np.zeros(len(modes))
    return run_job(
        lib, PbrJobKind.FORCED_AUDIO, sample_rate=rate,
        modes=modes, n_modes=len(modes), quad=quad, initial_q=initial_q,
        initial_v=initial_v, listener_real=real, listener_imag=imag,
        listener_stride=stride, forcing_tracks=forcing, out_audio=audio,
        final_q=final_q, final_v=final_v, n_samples=len(audio))


def _mode(ratio=0.01, frequency=1000.0, mass=2.0):
    omega = 2.0 * math.pi * frequency
    gamma = ratio * omega
    return np.array([[frequency, math.log(1000.0) / gamma, mass, 1.7]])


def _case(ratio=0.01, n=N):
    modes = _mode(ratio)
    gamma = math.log(1000.0) / modes[0, 1]
    radiation = np.array([0.3 * 2.0 * modes[0, 2] * gamma])
    forcing = np.array([0.4 * np.sin(np.arange(n) * 0.17) + 0.1])
    return modes, np.array([0.03]), np.array([0.02]), np.array([-0.1]), \
        radiation, forcing


def _state_matrices(row, rate):
    omega = 2.0 * math.pi * row[0]
    gamma = math.log(1000.0) / row[1]
    a = np.array([[0.0, 1.0], [-omega * omega, -2.0 * gamma]])
    augmented = np.zeros((3, 3))
    augmented[:2, :2] = a
    augmented[:2, 2] = [0.0, 1.0]
    discrete = expm(augmented / rate)
    return a, discrete[:2, :2], discrete[:2, 2]


def _speed_integral(a, state, u, rate):
    steady = np.array([u / (-a[1, 0]), 0.0])
    offset = state - steady
    total = 0.0
    for node, weight in zip(GAUSS_X, GAUSS_W):
        time = (node + 1.0) / (2.0 * rate)
        velocity = (steady + expm(a * time) @ offset)[1]
        total += weight * velocity * velocity
    return total / (2.0 * rate)


def _gain(values, fallback, mode, sample, stride):
    if values is None:
        return fallback
    return values[mode] if stride == 0 else values[mode, sample]


def _all_matrices(modes, rate):
    return [_state_matrices(row, rate) for row in modes]


def _initial_states(modes, initial_q, initial_v):
    states = [np.array([initial_q[j], initial_v[j]])
              for j in range(len(modes))]
    energy = sum(0.5 * row[2] * (state[1] ** 2
                  + (2.0 * math.pi * row[0]) ** 2 * state[0] ** 2)
                  for row, state in zip(modes, states))
    return states, energy


def _reference_outputs(n):
    return {key: np.zeros(n) for key in KEYS}


def _reference(modes, quad, initial_q, initial_v, radiation, forcing,
               rate=SR, listener_real=None, listener_imag=None,
               listener_stride=0):
    n = forcing.shape[1]
    outputs = _reference_outputs(n)
    audio = np.zeros(n)
    states, initial = _initial_states(modes, initial_q, initial_v)
    matrices = _all_matrices(modes, rate)
    work = radiated = loss = 0.0
    for i in range(n):
        energy = input_work = radiated_step = loss_step = 0.0
        for j, row in enumerate(modes):
            a, discrete, forcing_state = matrices[j]
            u = forcing[j, i]
            previous_q = states[j][0]
            speed2 = _speed_integral(a, states[j], u, rate)
            states[j] = discrete @ states[j] + forcing_state * u
            omega = 2.0 * math.pi * row[0]
            gamma = math.log(1000.0) / row[1]
            q, v = states[j]
            energy += 0.5 * row[2] * (v * v + omega * omega * q * q)
            input_work += row[2] * u * (q - previous_q)
            radiated_step += radiation[j] * speed2
            loss_step += (2.0 * row[2] * gamma - radiation[j]) * speed2
            accel = (u - 2.0 * gamma * v - omega * omega * q) / omega
            real = _gain(listener_real, row[3], j, i, listener_stride)
            imag = _gain(listener_imag, quad[j], j, i, listener_stride)
            audio[i] += real * v + imag * accel
        work += input_work
        radiated += radiated_step
        loss += loss_step
        values = (energy, work, radiated, loss)
        _store_reference(outputs, i, values)
        outputs["residual"][i] = energy - initial - work + radiated + loss
    return audio, outputs


@pytest.mark.parametrize("ratio", [0.01, 1.0, 2.0],
                         ids=["underdamped", "critical", "overdamped"])
def test_forced_energy_matches_fine_reference(native_lib, ratio):
    args = _case(ratio)
    outputs = _outputs(args[5].shape[1])
    _, expected = _reference(*args)
    assert _invoke_energy(native_lib, *args, outputs) == 0
    for key in KEYS[:4]:
        np.testing.assert_allclose(outputs[key], expected[key],
                                   rtol=2e-11, atol=2e-12)
    scale = max(float(np.max(np.abs(outputs[key]))) for key in KEYS[:4])
    assert np.max(np.abs(outputs["residual"])) <= 5e-12 * scale


def test_forced_pressure_includes_acceleration_term(native_lib):
    args = _case()
    audio = np.zeros(N)
    expected, _ = _reference(*args)
    assert _invoke_audio(native_lib, *args[:4], None, None, 0,
                         args[5], audio) == 0
    np.testing.assert_allclose(audio, expected, rtol=2e-11, atol=2e-12)


def test_constant_force_reaches_equilibrium(native_lib):
    modes = _mode(ratio=0.2, frequency=100.0)
    forcing = np.full((1, 4096), 2.0)
    radiation = np.array([0.0])
    outputs = _outputs(4096)
    assert _invoke_energy(native_lib, modes, None, None, None,
                          radiation, forcing, outputs) == 0
    assert abs(outputs["energy"][-1]) < 2e-5
    assert outputs["work"][-1] == pytest.approx(
        outputs["radiated"][-1] + outputs["loss"][-1]
        + outputs["energy"][-1], abs=1e-10)
    assert np.max(np.abs(outputs["residual"])) < 1e-10


def test_impulse_energy_and_work_are_positive(native_lib):
    modes = _mode(ratio=1.0e-300)
    forcing = np.zeros((1, 64))
    forcing[0, 0] = SR
    outputs = _outputs(64)
    assert _invoke_energy(native_lib, modes, None, None, None,
                          [0.0], forcing, outputs) == 0
    assert outputs["work"][0] > 0.0
    np.testing.assert_allclose(outputs["energy"], outputs["energy"][0],
                               rtol=2e-13, atol=2e-13)
    assert np.max(np.abs(outputs["residual"])) < 2e-12


def test_forced_free_decay_is_monotonic_with_initial_state(native_lib):
    modes = _mode()
    radiation = np.array([0.4 * 2.0 * modes[0, 2]
                          * math.log(1000.0) / modes[0, 1]])
    outputs = _outputs(512)
    assert _invoke_energy(native_lib, modes, None, [0.1], [0.2],
                          radiation, np.zeros((1, 512)), outputs) == 0
    assert np.all(np.diff(outputs["energy"]) <= 1e-14)
    np.testing.assert_array_equal(outputs["work"], 0.0)
    scale = max(float(np.max(np.abs(outputs["energy"]))),
                float(np.max(np.abs(outputs["loss"]))), 1e-30)
    assert np.max(np.abs(outputs["residual"])) <= 5e-12 * scale


def test_forced_negative_work_is_signed(native_lib):
    modes = _mode(ratio=1.0e-300)
    forcing = np.full((1, 1), 1.0)
    outputs = _outputs(1)
    assert _invoke_energy(native_lib, modes, None, [0.1], [-0.5],
                          [0.0], forcing, outputs) == 0
    assert outputs["work"][0] < 0.0
    scale = max(float(abs(outputs["energy"][0])),
                float(abs(outputs["work"][0])), 1e-30)
    assert abs(outputs["residual"][0]) <= 5e-12 * scale


def test_forced_prefix_and_repeatability(native_lib):
    args = _case()
    full, short, repeat = _outputs(N), _outputs(37), _outputs(N)
    fn = native_lib
    assert _invoke_energy(fn, *args, full) == 0
    prefix = (*args[:5], args[5][:, :37])
    assert _invoke_energy(fn, *prefix, short) == 0
    assert _invoke_energy(fn, *args, repeat) == 0
    for key in KEYS:
        np.testing.assert_array_equal(short[key], full[key][:37])
        np.testing.assert_array_equal(repeat[key], full[key])


def test_forced_energy_residual_stays_at_roundoff_through_tail(native_lib):
    modes = np.array([[1000.0, 0.2, 1.0, 1.0]])
    forcing = np.zeros((1, 2304))
    forcing[:, :1920] = 3.0
    outputs = _outputs(2304)
    assert _invoke_energy(native_lib, modes, None, None, None,
                          [0.1], forcing, outputs) == 0
    scale = max(float(np.max(np.abs(values)))
                for values in outputs.values())
    assert np.all(np.abs(outputs["residual"]) <= 2e-12 * scale)


@pytest.mark.parametrize("stride", [0, N], ids=["fixed", "moving"])
def test_forced_listener_gains_match_reference(native_lib, stride):
    args = _case()
    shape = (1,) if stride == 0 else (1, N)
    real = np.linspace(0.4, 1.2, int(np.prod(shape))).reshape(shape)
    imag = np.linspace(-0.02, 0.03, int(np.prod(shape))).reshape(shape)
    audio = np.zeros(N)
    expected, _ = _reference(*args, listener_real=real, listener_imag=imag,
                             listener_stride=stride)
    assert _invoke_audio(native_lib, *args[:4], real, imag,
                         stride, args[5], audio) == 0
    np.testing.assert_allclose(audio, expected, rtol=2e-11, atol=2e-12)


def test_forced_silent_modes_preserve_order_and_active_state(native_lib):
    modes = _mode().repeat(19, axis=0)
    modes[:, 0] = np.linspace(200.0, 4000.0, len(modes))
    modes[:, 3] = np.linspace(0.2, 2.0, len(modes))
    quad = np.linspace(-0.02, 0.03, len(modes))
    forcing = np.zeros((len(modes), N))
    active = np.array([2, 4, 5, 9, 11, 12, 13, 14, 17, 18])
    forcing[active] = np.sin(np.arange(N) * 0.17 + active[:, None])
    audio = np.zeros(N)
    final_q, final_v = np.zeros(len(modes)), np.zeros(len(modes))
    expected, _ = _reference(modes, quad, np.zeros(len(modes)),
                             np.zeros(len(modes)),
                             np.zeros(len(modes)), forcing)
    assert run_job(
        native_lib, PbrJobKind.FORCED_AUDIO, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=quad,
        initial_q=None, initial_v=None, listener_real=None,
        listener_imag=None, listener_stride=0, forcing_tracks=forcing,
        out_audio=audio, final_q=final_q, final_v=final_v,
        n_samples=N) == 0
    np.testing.assert_allclose(audio, expected, rtol=2e-11, atol=2e-12)
    silent = np.setdiff1d(np.arange(len(modes)), active)
    np.testing.assert_array_equal(final_q[silent], 0.0)
    np.testing.assert_array_equal(final_v[silent], 0.0)
    assert not np.any(np.signbit(final_q[silent]))
    assert not np.any(np.signbit(final_v[silent]))
    assert np.all(final_q[active] != 0.0)
    assert np.all(final_v[active] != 0.0)


def test_forced_zero_sign_inputs_match_positive_zero(native_lib):
    modes = _mode().repeat(3, axis=0)
    results = []
    for sign in (0.0, -0.0):
        forcing = np.full((3, 8), sign)
        audio = np.zeros(8)
        final_q, final_v = np.zeros(3), np.zeros(3)
        assert run_job(
            native_lib, PbrJobKind.FORCED_AUDIO, sample_rate=SR,
            modes=modes, n_modes=3, quad=None,
            initial_q=np.full(3, sign), initial_v=np.full(3, sign),
            listener_real=None, listener_imag=None, listener_stride=0,
            forcing_tracks=forcing, out_audio=audio, final_q=final_q,
            final_v=final_v, n_samples=8) == 0
        results.append((audio, final_q, final_v))
    for actual, expected in zip(results[1], results[0]):
        np.testing.assert_array_equal(actual, expected)


def test_forced_audio_overflow_has_no_writes(native_lib):
    modes, quad, iq, iv, _, forcing = _case()
    forcing.fill(1.0e308)
    audio = np.full(N, 0.25)
    final_q, final_v = np.full(1, 0.5), np.full(1, -0.5)
    assert run_job(
        native_lib, PbrJobKind.FORCED_AUDIO, sample_rate=SR,
        modes=modes, n_modes=1, quad=quad, initial_q=iq, initial_v=iv,
        listener_real=None, listener_imag=None, listener_stride=0,
        forcing_tracks=forcing, out_audio=audio, final_q=final_q,
        final_v=final_v, n_samples=N) == -2
    np.testing.assert_array_equal(audio, 0.25)
    np.testing.assert_array_equal(final_q, 0.5)
    np.testing.assert_array_equal(final_v, -0.5)


def test_forced_nonfinite_inputs_and_rendering_have_no_writes(native_lib):
    modes, quad, iq, iv, radiation, forcing = _case()
    outputs = _outputs(N, fill=0.25)
    forcing[0, 0] = np.nan
    fn = native_lib
    assert _invoke_energy(fn, modes, quad, iq, iv, radiation, forcing,
                          outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)
    forcing[0, 0] = 1.0e308
    assert _invoke_energy(fn, modes, quad, iq, iv, radiation, forcing,
                          outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)


def test_forced_invalid_resistance_has_no_writes(native_lib):
    modes, quad, iq, iv, radiation, forcing = _case()
    radiation[0] = 1.0e9
    outputs = _outputs(fill=0.25)
    assert _invoke_energy(native_lib, modes, quad, iq, iv,
                          radiation, forcing, outputs) == -2
    for values in outputs.values():
        np.testing.assert_array_equal(values, 0.25)

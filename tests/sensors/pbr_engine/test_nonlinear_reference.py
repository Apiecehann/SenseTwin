"""Continuous stick/slip reference for a preloaded, finite-radius port."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from sensetwin.sensors.audio.pbr_engine.physics.modal_patch import Mechanism
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.native_nonlinear import (
    measure_nonlinear,
)
from sensetwin.sensors.audio.pbr_engine.render.shared_work import BankInput
from test_native_parity import SR, native_lib
from test_prefix_balance import A, LEFT, RIGHT

N = 12
TIME = np.arange(1, N + 1) / SR
FINE = 512
K, KT, MU, BASE, R = 1.e5, 6.e4, .4, 2., .01
LOAD = np.array([.23, -.12, .08, -.32, .17, -.09])
FREQ = np.arange(300., 1500., 200.)
OMEGA = 2 * np.pi * FREQ
MASS = np.linspace(.04, .08, 6)
RT60 = np.linspace(.1, .3, 6)
DAMPING = MASS * 2 * np.log(1000.) / RT60
RADIATION = np.linspace(.2, .6, 6)
SPANS = ((LEFT, slice(3)), (RIGHT, slice(3, 6)))

# Each mode contributes translation and rotation at the contact.
PORT = np.array([
    [-1., .1, .3, 1., .2, -.1],
    [.2, -.9, .1, -.1, 1., .3],
    [.1, .3, -1., .2, -.1, .8],
    [10., -50., 25., 20., 60., -10.],
    [30., 12., -32., -5., -15., -40.],
    [-30., -40., 39., 27., -21., 37.],
])


def _yield(t, y, speed, sliding):
    gap, *shear = y[12:18]
    return KT * np.linalg.norm(shear) - MU * (BASE - K * gap)


_yield.terminal = True


def _slip_rate(x, travel):
    # Differentiate KT |shear| = mu N. Plastic flow is radial, while
    # tangential travel orthogonal to the traction turns its direction.
    axis = x[1:] / np.linalg.norm(x[1:])
    speed = axis @ travel[1:] + MU * K / KT * travel[0]
    assert speed > 0.
    return axis * speed


def _rates(t, y, speed, sliding):
    """Advance modal and elastic states and integrate impulse and power."""
    q, v, x = y[:18].reshape(3, 6)
    normal = BASE - K * x[0]
    assert normal > 0.
    wrench = -KT * x
    wrench[0] = normal
    wrench[3:] *= R
    travel = speed + PORT @ v
    travel[3:] *= R
    slip = _slip_rate(x, travel) if sliding else np.zeros(5)
    travel[1:] -= slip
    fn = normal * PORT[0]
    ft = wrench[1:] @ PORT[1:]
    acc = (fn + ft + LOAD - DAMPING * v) / MASS - OMEGA**2 * q
    power = (BASE * (PORT[0] @ v), BASE * speed[0] - wrench @ speed,
             MU * normal * np.linalg.norm(slip))
    return np.concatenate((v, acc, travel, wrench, v*v, fn*v, ft*v, power))


def _reference(speed, divisions):
    """Integrate through first yield and then along the Coulomb surface."""
    options = dict(method="RK45", dense_output=True, rtol=1.e-11,
                   atol=1.e-18, max_step=1 / (SR * divisions))
    stick = solve_ivp(_rates, (0., TIME[-1]), np.zeros(45), events=_yield,
                      args=(speed, False), **options)
    assert stick.status == 1
    onset = stick.t[-1]
    slide = solve_ivp(_rates, (onset, TIME[-1]), stick.y[:, -1],
                      args=(speed, True), **options)
    assert slide.success
    before = TIME <= onset
    y = np.hstack((stick.sol(TIME[before]), slide.sol(TIME[~before])))
    return y, onset


def _native(lib, speed, tolerance):
    modes = np.column_stack((FREQ, RT60, MASS, np.ones(6)))
    banks = {}
    ports = {}
    forces = {}
    for key, s in SPANS:
        banks[key] = BankInput(modes[s], RADIATION[s], np.zeros((2, 3)))
        ports[key] = PORT[:, s]
        forces[key] = np.tile(LOAD[s, None], N)
    move = np.tile(speed / SR, (N, 1))
    link = Mechanism(A, ports, K, KT, MU, BASE, R, move)
    return measure_nonlinear(NativeBatch(lib), banks, {A: link}, N,
                             forces=forces, tolerance=tolerance)


def _error(actual, expected):
    """Scale each channel by its own peak to retain weak axes and torques."""
    peak = np.max(abs(expected), axis=-1)
    assert np.all(peak > 0.)
    return np.max(np.max(abs(actual - expected), axis=-1) / peak)


def _bank_errors(measurement, y, key, s):
    q, v, _, _, speed2, normal, shear = y[:42].reshape(7, 6, N)[:, s]
    terminal = np.array([q[:, -1], v[:, -1]])
    velocity = np.diff(q, prepend=0., axis=1) * SR
    acceleration = np.diff(v, prepend=0., axis=1) * SR
    motion = measurement.motion[key]
    energy = .5 * MASS[s] @ (v**2 + (OMEGA[s, None] * q)**2)
    radiated = RADIATION[s] @ speed2
    loss = (DAMPING[s] - RADIATION[s]) @ speed2
    external = LOAD[s] @ q
    work = normal.sum(0) + shear.sum(0) + external
    expected = np.array([energy, work, radiated, loss, external,
                         normal.sum(0), shear.sum(0)])
    prefix = measurement.prefixes[key][[0, 1, 2, 3, 5, 6, 7]]
    return (
        _error(motion.real, velocity),
        _error(motion.imag * OMEGA[s, None], acceleration),
        _error(measurement.terminal[key][..., None], terminal[..., None]),
        _error(prefix, expected),
    )


def _contact_errors(trace, y, speed):
    q, _, x, impulse = y[:24].reshape(4, 6, N)
    wrench = np.diff(impulse, prepend=0., axis=1) * SR
    position = speed[:, None] * TIME + PORT @ q
    displacement = np.diff(position, prepend=0., axis=1)
    energy = .5 * (K * x[0]**2 + KT * np.sum(x[1:]**2, axis=0))
    work = np.array([trace.baseline_j, trace.motion_j, trace.dissipation_j])
    carried = np.array(trace.closing.elastic_m)
    return (
        _error(trace.wrench.T, wrench),
        _error(trace.displacement.T, displacement),
        _error(trace.elastic_m.T, x),
        _error(carried[:, None], x[:, -1:]),
        _error(trace.stored_j, energy),
        _error(work, np.diff(y[42:], prepend=0., axis=1)),
    )


def _errors(result, y, onset, speed):
    trace = result.traces[A]
    assert np.max(trace.divisions) < FINE
    np.testing.assert_array_equal(trace.sliding, TIME > onset)
    assert trace.closing.sliding
    assert not trace.parameter_j.any()
    errors = list(_contact_errors(trace, y, speed))
    for key, span in SPANS:
        errors.extend(_bank_errors(result.measurement, y, key, span))
    return np.array(errors)


@pytest.mark.parametrize("normal_speed", [.03, -.03])
def test_six_axis_slip(native_lib, normal_speed):
    speed = np.array([normal_speed, .08, -.04, 5., 7., -4.])
    coarse, start = _reference(speed, 32)
    fine, onset = _reference(speed, FINE)
    assert TIME[0] < onset < TIME[-1]
    assert abs(onset - start) * SR < 1.e-9
    assert _error(coarse, fine) < 1.e-9
    # Local state tolerance need not bound derived work or accumulated
    # motion. Check their accuracy and convergence separately.
    default = _native(native_lib, speed, 1.e-3)
    refined = _native(native_lib, speed, 2.5e-4)
    initial = _errors(default, fine, onset, speed)
    final = _errors(refined, fine, onset, speed)
    np.testing.assert_array_less(initial, .004)
    np.testing.assert_array_less(final, .001)
    np.testing.assert_array_less(final, .5 * initial)

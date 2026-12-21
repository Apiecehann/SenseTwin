"""Contact-space work, rollback and reciprocal generalized increments."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.modal_patch import (
    Mechanism, State,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind,
)
from sensetwin.sensors.audio.pbr_engine.render.native_nonlinear import (
    measure_nonlinear,
)
from sensetwin.sensors.audio.pbr_engine.render.shared_work import BankInput
from test_native_parity import native_lib
from test_prefix_balance import A, B, LEFT, RIGHT, ROBOT

MODES = np.tile([400., .3, .05, 1.], (6, 1))
BANK = BankInput(MODES, np.full(6, .1), np.zeros((2, 6)))
BANKS = {LEFT: BANK, RIGHT: BANK}
PORTS = {LEFT: -np.eye(6), RIGHT: np.eye(6)}
LOADED = Mechanism(A, PORTS, 1.e5, 5.e4, .4, 2., .01)
N = 32


def _solve(lib, link, **kwargs):
    return measure_nonlinear(NativeBatch(lib), BANKS, {A: link}, N, **kwargs)


def _balance(result, opening=0.):
    supply = opening + sum(w[-1] for w in result.external_j.values())
    sinks = 0.
    for trace in result.traces.values():
        supply += (trace.parameter_j + trace.baseline_j + trace.motion_j).sum()
        sinks += trace.stored_j[-1] + trace.dissipation_j.sum()
        assert min(trace.dissipation_j) >= 0.
    for _, bank in result.measurement.banks:
        assert min(bank.radiated_j, bank.loss_j) >= 0.
        sinks += bank.stored_j + bank.radiated_j + bank.loss_j
    assert sinks == pytest.approx(supply, rel=1.e-10, abs=1.e-18)


def _movement():
    move = np.zeros((N, 6))
    move[:, 1:3] = [2.e-6, -1.e-6]
    move[:, 3:] = [-1.e-4, 2.e-4, 3.e-4]
    return move


def test_stick_slip_and_reciprocity(native_lib):
    move = _movement()
    full = replace(LOADED, movement=move)
    result = _solve(native_lib, full)
    _balance(result)
    trace = result.traces[A]
    assert np.all(np.any(trace.wrench, axis=0))
    assert trace.sliding[0] == 0 < trace.sliding[-1]
    assert trace.dissipation_j.sum() > 0
    assert np.max(trace.divisions) >= 8
    expected = sum(row @ result.measurement.terminal[key][0]
                   for key, row in PORTS.items())
    np.testing.assert_allclose((trace.displacement - move).sum(axis=0),
                               expected, atol=1.e-18)
    point = _solve(native_lib, replace(full, radius_m=0.))
    assert not point.traces[A].wrench[:, 3:].any()
    assert not point.measurement.terminal[LEFT][:, 3:].any()
    _balance(point)


def test_parameter_work_at_rest(native_lib):
    # External counterforces hold both banks at rest as stiffness changes.
    k = np.linspace(1.e5, 2.e5, N)
    x = -1.e-6
    opening = State((x, 0., 0., 0., 0., 0.), k[0])
    link = Mechanism(A, PORTS, k, opening=opening)
    forces = {b: row[0, :, None] * k * x for b, row in PORTS.items()}
    result = _solve(native_lib, link, forces=forces)
    trace = result.traces[A]
    expected = .5 * (k[-1] - k[0]) * x**2
    assert trace.parameter_j.sum() == pytest.approx(expected, rel=1.e-12)
    assert trace.motion_j.sum() == trace.baseline_j.sum() == 0.
    _balance(result, .5 * k[0] * x**2)


def test_signed_modal_work_and_mean_motion(native_lib):
    forces = np.zeros((6, N))
    forces[1, :N//2] = 1.
    forces[1, N//2:] = -.5
    result = _solve(native_lib, LOADED, forces={RIGHT: forces})
    _balance(result)
    work = np.diff(result.external_j[RIGHT], prepend=0.)
    assert min(work) < 0 < max(work)
    observed = result.measurement.motion[RIGHT].sum(axis=1) / 48000
    q, v = result.measurement.terminal[RIGHT]
    np.testing.assert_allclose(observed.real, q, atol=1.e-20)
    np.testing.assert_allclose(observed.imag * (2*np.pi*400), v, atol=1.e-18)


def test_rank_deficient_shared_modes(native_lib):
    # Equal reference compressions must unload at the same instant.
    second = replace(LOADED, event=B, preload_n=1., stiffness=5.e4)
    links = {A: LOADED, B: second}
    joint = measure_nonlinear(NativeBatch(native_lib), BANKS, links, N)
    equivalent = _solve(native_lib, replace(LOADED, stiffness=1.5e5,
                                             preload_n=3.))
    for k in BANKS:
        np.testing.assert_allclose(joint.measurement.terminal[k],
                                   equivalent.measurement.terminal[k],
                                   atol=1.e-15)
    _balance(joint)


def test_chained_system_and_partition(native_lib):
    second = replace(LOADED, event=B, pickup={RIGHT: -np.eye(6),
                                              ROBOT: np.eye(6)})
    banks = {**BANKS, ROBOT: BANK}
    links = {A: replace(LOADED, movement=_movement()), B: second}
    batch = NativeBatch(native_lib)
    ref = measure_nonlinear(batch, banks, links, N)
    _balance(ref)
    cut = 11
    start = {**links, A: replace(links[A], movement=_movement()[:cut])}
    first = measure_nonlinear(batch, banks, start, cut)
    end = {k: replace(link, opening=first.traces[k].closing)
           for k, link in links.items()}
    end[A] = replace(end[A], movement=_movement()[cut:])
    continued = {k: replace(b, initial=first.measurement.terminal[k])
                 for k, b in banks.items()}
    last = measure_nonlinear(batch, continued, end, N-cut)
    for k in banks:
        observed = np.hstack((first.measurement.motion[k],
                              last.measurement.motion[k]))
        np.testing.assert_array_equal(observed, ref.measurement.motion[k])


def test_release_has_no_spontaneous_energy(native_lib):
    opening = State((-2.e-6, 1.e-6, 0., 0., 0., 0.), 1.e5, 5.e4)
    link = replace(LOADED, preload_n=0., opening=opening)
    solved = _solve(native_lib, link)
    _balance(solved, .5 * (1.e5 * (2.e-6)**2 + 5.e4 * 1.e-12))
    assert not solved.traces[A].motion_j.any()


def test_atomic_exhaustion(native_lib):
    other = (0, "fourth")
    added = {ROBOT: BANK, other: BANK}
    banks = {**BANKS, **added}
    second = replace(LOADED, event=B, pickup=dict(zip(added, PORTS.values())))
    crossing = replace(LOADED, preload_n=0., movement=-np.eye(N, 6)*1.e-6)
    batch = NativeBatch(native_lib)
    dispatch = batch._run_jobs
    outputs = []

    def traced(jobs, count, options, statuses):
        assert all(j.kind == PbrJobKind.NONLINEAR_INTERVAL for j in jobs)
        for job in jobs:
            job.data.nonlinear_interval.terminal[0] = 42.
        code = dispatch(jobs, count, options, statuses)
        outputs.extend(j.data.nonlinear_interval.terminal[0] for j in jobs)
        return code

    batch._run_jobs = traced
    with pytest.raises(RuntimeError, match="code -2"):
        measure_nonlinear(batch, banks, {A: crossing, B: second}, N,
                          max_depth=1)
    assert outputs == [42., 42.]
    assert not BANK.initial.any()
    _balance(measure_nonlinear(batch, banks, {A: crossing, B: second}, N))

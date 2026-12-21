"""Independent held-mode and contact work checks on the ordered path."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from sensetwin.sensors.audio.automatic_contact_point_scene import (
    render_measured_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind,
)
from sensetwin.sensors.audio.pbr_engine.render.native_linear import (
    measure_linear,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_link import Link, track
from sensetwin.sensors.audio.pbr_engine.render.shared_work import Drive
from test_measured_point_scene import _record
from test_native_interval import _same
from test_native_parity import SR, native_lib
from test_point_scene import observations
from test_shared_bridge import A, BANK, LEFT, RIGHT

ONE = replace(BANK, modes=BANK.modes[:1], initial=BANK.initial[:, :1],
              radiation=BANK.radiation[:1])
MOVING = replace(ONE, initial=np.array([[2.e-5], [.7]]))
BANKS = {LEFT: MOVING, RIGHT: ONE}


def _link(count, x=0., stiffness=3.e8):
    pickup = {LEFT: np.ones(1), RIGHT: -np.ones(1)}
    return Link(A, ((x, 0., 0.), (x, 0., 0.)), ("a", "b"), pickup,
                count, stiffness, 15., .01)


def _step(n, *links):
    f = np.zeros((1, n))
    drives = {k: {A: Drive(f, f)} for k in BANKS} if links else {}
    return SimpleNamespace(length=n, links=links, drives=drives)


def _reference(links):
    f, rt, mass, _ = ONE.modes[0]
    w = 2 * np.pi * f
    decay = 2 * np.log(1000.) / rt
    zoh = expm(np.array([[0., 1., 0.], [-w*w, -decay, 1./mass],
                        [0., 0., 0.]]) / SR)
    j = np.array([[link.pickup[k][0] for k in BANKS] for link in links])
    free = zoh[:2, :2] @ np.hstack([b.initial for b in BANKS.values()])
    dq = free[0] - np.array([b.initial[0, 0] for b in BANKS.values()])
    d = np.diag([.5 * l.stiffness + SR * l.damping for l in links])
    h = zoh[0, 2] * j @ j.T
    force = np.linalg.solve(np.eye(len(links)) + d @ h, -d @ j @ dq)
    return free + np.outer(zoh[:2, 2], j.T @ force), force


@pytest.mark.parametrize("second", [False, True])
def test_exact_held_modes_singular_contact_response(native_lib, second):
    first = _link(1)
    links = (first, _link(1, .02, 7.e8)) if second else (first,)
    measured, = measure_linear(NativeBatch(native_lib), BANKS,
                               [_step(1, *links)], {})
    expected, force = _reference(links)
    actual = np.hstack([measured.terminal[k] for k in BANKS])
    np.testing.assert_allclose(actual, expected, rtol=2.e-12)
    traces = measured.transmission.traces.values()
    np.testing.assert_allclose([t.force_n[0] for t in traces], force)
    assert measured.motion[LEFT][0, 0].real == .7
    assert measured.motion[RIGHT][0, 0].real == 0.
    _, _, mass, _ = ONE.modes[0]
    omega = 2 * np.pi * ONE.modes[0, 0]
    acceleration = omega * measured.motion[RIGHT][0, 0].imag
    assert acceleration == pytest.approx(-force.sum() / mass)


def _energy(report):
    return sum(s.energy_j for s in report.closing.values())


def _balance(measurement, initial):
    report = measurement.transmission
    modal = sum(b.stored_j for _, b in measurement.banks)
    decay = sum(b.radiated_j + b.loss_j for _, b in measurement.banks)
    end = modal + _energy(report)
    expected = initial + report.parameter_j - report.loss_j - decay
    assert end == pytest.approx(expected, rel=2.e-11)
    return end


def _start():
    q, v = MOVING.initial[:, 0]
    f, _, m, _ = MOVING.modes[0]
    return .5 * m * ((q * 2 * np.pi * f)**2 + v**2)


def test_pressure_update_and_opening(native_lib):
    batch = NativeBatch(native_lib)
    steps = [_step(15, _link(15)), _step(6, _link(6, .001, 6.e8)),
             _step(8), _step(3, _link(3))]
    first, changed, gap, resumed = measure_linear(batch, BANKS, steps, {})
    e1 = _balance(first, _start())
    assert e1 < _start()
    e2 = _balance(changed, e1)
    e3 = _balance(gap, e2)
    assert _balance(resumed, e3) < e3 < e2
    assert changed.transmission.parameter_j == pytest.approx(
        _energy(first.transmission))
    assert gap.transmission.parameter_j == -_energy(changed.transmission)
    assert not gap.transmission.closing
    assert resumed.transmission.parameter_j == 0.
    banks = {k: replace(b, initial=first.terminal[k])
             for k, b in BANKS.items()}
    separate = measure_linear(batch, banks, steps[1:],
                              first.transmission.closing)
    for actual, ref in zip(separate, (changed, gap, resumed), strict=True):
        np.testing.assert_array_equal(actual.terminal[RIGHT],
                                      ref.terminal[RIGHT])


def test_expiry_inside_step(native_lib):
    batch = NativeBatch(native_lib)
    whole, = measure_linear(batch, BANKS, [_step(20, _link(12))], {})
    before, after = measure_linear(batch, BANKS, [_step(12, _link(12)),
                                                  _step(8)], {})
    assert not whole.transmission.closing
    _balance(whole, _start())
    assert whole.transmission.parameter_j == -_energy(before.transmission)
    np.testing.assert_array_equal(whole.terminal[LEFT], after.terminal[LEFT])


def test_relabel_and_separate():
    links = (_link(5), _link(5, .02))
    start = track({}, links)
    moved = track(start, (_link(5, .021), _link(5, -.001)))
    assert moved[A, 0].anchors[0][0] == -.001
    assert moved[A, 1].anchors[0][0] == .021
    far = track(moved, (_link(5, .1),))
    assert moved.keys().isdisjoint(far)


def test_ordered_measured_contact(native_lib, observations):
    batch = NativeBatch(native_lib)
    dispatch = batch._run_jobs
    calls = []

    def capture(jobs, count, options, statuses):
        calls.extend(j.data.linear_interval.n_steps for j in jobs
                     if j.kind == PbrJobKind.LINEAR_INTERVAL)
        return dispatch(jobs, count, options, statuses)

    batch._run_jobs = capture
    a, b = map(_record, observations)
    combined = replace(a, point_bindings=a.point_bindings + b.point_bindings)
    whole = render_measured_interval(batch, combined, observation_start_s=0.)
    assert calls == [24]
    report = whole[0].verified.measurement.transmission
    assert report.loss_j > 0.
    assert _energy(report) > 0.
    _check_report(whole)
    start = render_measured_interval(batch, a, observation_start_s=0.)
    end = render_measured_interval(batch, b, observation_start_s=0.,
                                   previous=start[-1])
    for item, replay in zip(whole, start + end, strict=True):
        _same(item.verified, replay.verified)


def _check_report(steps):
    from sensetwin.learning.visualization.audio_report import energy_audit
    from sensetwin.sensors.audio.strict_session import PointEnergy

    total = PointEnergy()
    for item in steps:
        total = total.advance(item.verified)
        audit = energy_audit(None, dict(measured_points=True,
                                         **total.metrics()))
        assert abs(audit["balance_residual_j"]) <= audit["balance_tolerance_j"]
        report = item.verified.measurement.transmission
        assert audit["contact_storage_j"] == pytest.approx(_energy(report))
    assert audit["contact_storage_j"] == 0.
    assert audit["parameter_work_j"] < 0.
    assert audit["contact_loss_j"] > 0.


def test_transactional_failure(native_lib):
    batch = NativeBatch(native_lib)
    dispatch = batch._run_jobs

    def corrupt(jobs, count, options, statuses):
        d = jobs[0].data.linear_interval
        d.links[2] = -1.
        d.terminal[0] = 42.
        result = dispatch(jobs, count, options, statuses)
        assert d.terminal[0] == 42.
        return result

    batch._run_jobs = corrupt
    with pytest.raises(RuntimeError, match="-2"):
        measure_linear(batch, BANKS, [_step(1, _link(1))], {})


def test_three_bank_work_and_reciprocity(native_lib):
    batch = NativeBatch(native_lib)
    third = (0, "third")
    banks = dict(BANKS)
    banks[LEFT] = banks[third] = ONE
    n = 27
    first = _link(n)
    second = replace(first, event=(0, (3, 4)),
                     pickup={RIGHT: np.ones(1), third: -np.ones(1)})
    links = (first, second)
    forward = _driven(batch, banks, links, LEFT, n)
    backward = _driven(batch, banks, links, third, n)
    np.testing.assert_allclose(forward.terminal[third],
                               backward.terminal[LEFT], rtol=1.e-12)
    report = forward.transmission
    external = sum(r[:, -1].sum() for r in report.external.values())
    assert external == pytest.approx(forward.terminal[LEFT][0, 0])
    assert forward.terminal[third][0, 0] != 0.
    _balance(forward, external)
    for trace in report.traces.values():
        closing = sum(j @ forward.terminal[k][0]
                      for k, j in trace.link.pickup.items())
        assert trace.end.extension_m == pytest.approx(closing, rel=2.e-12)


def _driven(batch, banks, links, driven, n):
    drives = {k: {} for k in banks}
    zeros = np.zeros((1, n))
    for link in links:
        for key in link.pickup:
            drives[key][link.event] = Drive(zeros, zeros)
    event, = drives[driven]
    drives[driven][event] = Drive(np.ones((1, n)), zeros)
    step = SimpleNamespace(length=n, links=links, drives=drives)
    return measure_linear(batch, banks, [step], {})[0]


def test_rigid_endpoint_has_zero_work(native_lib):
    batch = NativeBatch(native_lib)
    fixed = replace(ONE, modes=ONE.modes[:0], initial=ONE.initial[:, :0],
                    radiation=ONE.radiation[:0])
    banks = {LEFT: MOVING, RIGHT: fixed}
    link = replace(_link(8), pickup={LEFT: np.ones(1), RIGHT: np.zeros(0)})
    record = _step(8, link)
    empty = np.zeros((0, 8))
    record.drives[RIGHT][A] = Drive(empty, empty)
    result, = measure_linear(batch, banks, [record], {})
    trace, = result.transmission.traces.values()
    assert not trace.modal_work_j[RIGHT].any()
    assert trace.force_n.any()
    assert _balance(result, _start()) < _start()

"""Reference integrals and transaction checks for material contact."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
    Accuracy, ContactField, Law, Mismatch, Panel, Path, Target,
)


LAW = Law(1., 1., (.5, .25))
PAIR = (2, 4)
AREA = (0., 1., 0., 1.)


def panel(rate, start=0., stop=1., bounds=AREA, pair=PAIR):
    def sample(u, v):
        return Path(
            [[u, v, 0]], np.eye(3), [[0, 0, -1], rate(u)*(stop-start)],
            [[0, 0, 0]], np.eye(3),
        )
    return Panel(start, stop, pair, bounds, sample)


def speed(u):
    return np.array([1., 0, 0])


def test_opposite_slides():
    p = panel(lambda u: np.array([np.sign(u-.5), 0., 0.]))
    field = ContactField(LAW, Accuracy(seed=2))
    result = field.trial([p]).result
    assert_allclose(result.linear_ns, [0., 0., 1.], atol=1.e-14)
    assert result.heat_j == pytest.approx(.25)
    assert result.closing_j == pytest.approx(.625)
    assert result.modal_j == pytest.approx(-.375)
    assert abs(result.residual_j) < 1.e-14


def test_partial_stick_and_reversal():
    p = panel(lambda u: speed(u)*(.25 if u < .5 else 1.))
    f = ContactField(LAW, Accuracy(seed=2))
    first = f.trial([p])
    first.commit()
    assert first.result.heat_j == pytest.approx(.125)
    assert {n.sliding[0] for n in first.result.nodes} == {False, True}
    second = f.trial([panel(lambda u: -2*speed(u), 1, 2)])
    assert second.result.heat_j == pytest.approx(.5625)
    assert abs(second.result.residual_j) < 1.e-14


def test_rollback_stale_proposal_and_block_independence():
    f = ContactField(LAW)
    a, b = panel(speed, 0., .3), panel(speed, .3, 1.)
    full = f.trial([a, b])
    full.commit()
    full.rollback()
    retry = f.trial([a])
    retry.commit()
    token = object()
    later = f.trial([b], token=token)
    with pytest.raises(RuntimeError):
        later.commit(object())
    later.commit(token)
    combined = retry.result.integral+later.result.integral
    assert_allclose(full.result.integral, combined)
    later.rollback()
    stale = f.trial([b])
    with pytest.raises(ValueError):
        f.trial([a])
    with pytest.raises(RuntimeError):
        stale.commit()


def test_angular_impulse_world_origin_and_signed_reversed_shapes():
    plus = np.array([1., -1., 0.])[:, None]
    data = SimpleNamespace(
        shape0=np.array([2, 4, 5]), shape1=np.array([4, 2, 2]),
        linear=plus*[-.375, 0., 1.], couple=plus*[0., 0., .25],
        angular=plus*[.5, -.5, .4375],
    )
    frames = [
        SimpleNamespace(start=t, dt=.5, impulses=data) for t in (0., .5)
    ]
    for key in ("linear", "angular", "couple"):
        getattr(data, key)[:] /= 4
    with pytest.raises(ValueError):
        Target.from_intervals(frames, *PAIR)
    spin = lambda frame: [0., 0., -1.]
    target = Target.from_intervals(frames, *PAIR, spin=spin)
    field = ContactField(LAW)
    p = panel(speed)
    trial = field.trial([p], target)
    assert_allclose(trial.result.impulse_residual, 0, atol=1.e-14)
    assert target.couple_work_j == pytest.approx(-.25)
    assert_allclose(trial.result.angular_nms, [.5, -.5, .4375])
    data.angular[0, 1] += .4
    invalid = Target.from_intervals(frames, *PAIR, spin=spin)
    with pytest.raises(Mismatch) as exc:
        field.trial([p], invalid)
    assert_allclose(exc.value.angular, [0., -.8, 0.], atol=1.e-14)
    with pytest.raises(RuntimeError):
        trial.commit()
    assert_allclose(target.angular, [.5, -.5, .4375])


def test_all_modes_and_rotated_frame():
    frame = np.roll(np.eye(3), 1, axis=0)
    trace = np.zeros((3, 257))
    trace[1, -1] = 2.
    modal = np.zeros((2, 257))
    modal[1, -1] = .25
    path = Path(
        [[0., 1., 0.]], trace, modal,
        [[-1., 0., 0.], [0., .5, 0.]], frame,
    )
    p = Panel(0, 1, PAIR, AREA, lambda u, v: path)
    result = ContactField(LAW).trial([p]).result
    assert_allclose(result.linear_ns, [1., -.375, 0.])
    assert result.generalized_impulse[-1] == pytest.approx(-.75)
    assert result.modal_j == pytest.approx(-.1875)
    assert result.imposed_j == pytest.approx(-.1875)
    assert abs(result.residual_j) < 1.e-14


def test_exhaustion():
    f = ContactField(LAW, Accuracy(capacity=1))
    with pytest.raises(ArithmeticError):
        f.trial([panel(speed)])


def test_force_projection_uses_true_slider_transition():
    f = ContactField(LAW, Accuracy(moment_order=6))
    result = f.trial([panel(speed, 4., 5.)]).result
    moments = result.generalized_moments()
    assert_allclose(moments[0], result.generalized_impulse)
    # Integrate -min(t, 1/2) against each shifted Legendre polynomial.
    for i, moment in enumerate(moments):
        p = np.polynomial.Legendre.basis(i, domain=[0., 1.])
        basis = p.convert(kind=np.polynomial.Polynomial)
        stick = (basis*np.polynomial.Polynomial([0., -1.])).integ()
        slip = (-.5*basis).integ()
        exact = stick(.5)+slip(1.)-slip(.5)
        assert_allclose(moment[0], exact, atol=1.e-12)

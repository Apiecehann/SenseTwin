"""Short installed A05 trials and rejection boundaries."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import aud05_dispersion as law
from sensetwin.envs.sim2real_bench.aud05_continuous import (
    Grid, Resolution, Solve, bind, build, continuous_box,
)
from sensetwin.envs.sim2real_bench.aud05_law import SCALE
from sensetwin.envs.sim2real_bench.audio_intervals import Candidate
from sensetwin.sensors.audio.pbr_engine.physics.continuous_string import (
    Drive, Unresolved, assessment, session,
)


def test_dispersion():
    assert law.K*SCALE == pytest.approx(np.pi)
    load = law.preload([440., 0., .4, .42])
    assert law.pitch(load, -.02) == pytest.approx(440.)
    assert law.pitch(load, law.correction(440., 460.)-.02) == pytest.approx(
        460.)
    with pytest.raises(ValueError):
        law.pitch(load, -1e4)


def _trial(domain, n):
    resolution = Resolution(n, Solve(1, 3, 1e-16), 1)
    model, start = bind(34., domain, resolution, passive=True)
    axis = model.bank.frames[0, :, 0]
    p = model.blade.nut_m+axis*.233+[0., 0., .00065]

    def drive(t):
        v = np.tile([-.12, .01, .04], (len(t), 1))
        return Drive(p+t[:, None]*v, v, 50*t*t, 100*t, np.full(len(t), 100.))

    step = model.step(start, 1e-6, drive)
    assert not np.any(start.box.air.field)
    assert abs(step.residuals()).sum() < 1e-13
    assert step.pick_j < 0 < step.nut_j
    assert step.bridge_j > 0
    assert step.change_j[1] > 0
    assert np.all(abs(model.bank.frames[0].T @ step.saddle_n) > 0)
    assert step.state.box.air.energy_j > 0
    return assessment.measure(model, [step], [[.418, .176, .065]])


def test_wet_pluck_requires_more_modes():
    domain = continuous_box(cells=3, margin=.026)
    coarse = _trial(domain, 6)
    fine = _trial(domain, 12)
    report = assessment.compare([coarse], [fine])
    assert report["velocity"] > 1
    with pytest.raises(Unresolved, match="velocity"):
        session._validate(report)


def _setup(step, rate):
    labels = ["/SoftGripPick", "/SingleStringUkulele/Button"]
    scene = dict(body_label=np.array(labels), body_com=np.zeros((2, 3)),
                 tuning=[440, 0, 0, 0], origin=0.)
    pose = [[.4, .07, .1, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, 1]]
    m = NS(pose=np.array(pose), twist=np.zeros((2, 6)))
    part = NS(start=0., dt=1/rate, before=m, after=m)
    grid = Grid(Resolution(3, Solve(step, 2, 1e-13), 1), 3, .025)
    advance = build(NS(scene=scene), grid=grid, budget=1,
                    margin=.026, rate=rate)
    return advance, Candidate(0., (part,), 0)


def test_joint_publication():
    advance, candidate = _setup(1, 384000)
    before = advance.session.record
    proposal = advance.trial(candidate)
    assert advance.session.record is before
    with pytest.raises(ValueError, match="uncommitted"):
        proposal.publish(None)
    with pytest.raises(ValueError, match="stale"):
        proposal.commit(())
    proposal.commit(candidate.motion)
    observed = []
    proposal.publish(lambda t, read: observed.append(
        (t, read([[.42, .10, .068]]))))
    (time, (pressure, speed)), = observed
    assert time == 0.
    assert not np.any(pressure)
    assert not np.any(speed)
    assert len(advance.session.record.continuations) == 8
    proposal.rollback()
    assert advance.session.record is before


def test_rejected_grid_retains_opening():
    advance, candidate = _setup(1, 24000)
    before = advance.session.record
    with pytest.raises(Unresolved, match="CFL"):
        advance.trial(candidate)
    assert advance.session.record is before


def test_modal_error_includes_unshared_modes():
    a = np.array([[[3., 1.]]])
    b = np.array([[[3., 4., 4.]]])
    expected = 5/np.sqrt(2)
    assert assessment._material(a, b) == pytest.approx(expected)
    assert assessment._material(b, a) == pytest.approx(expected)
    np.testing.assert_array_equal(a, [[[3., 1.]]])
    np.testing.assert_array_equal(b, [[[3., 4., 4.]]])
    with pytest.raises(ValueError, match="incompatible"):
        assessment._material(a, np.repeat(b, 2, axis=0))


def test_refine_after_quiet_commit(monkeypatch):
    def refine_strings(grid):
        return Grid(grid.strings.finer(), grid.cells, grid.spacing)

    monkeypatch.setattr(Grid, "finer", refine_strings)
    rate = 384000
    advance, first = _setup(1, rate)
    advance.trial(first).commit(first.motion)
    stream = advance.session
    previous = stream.record
    stream.budget = 2
    validate = session._validate

    def reject_once(report):
        monkeypatch.setattr(session, "_validate", validate)
        validate(dict(velocity=2.))

    monkeypatch.setattr(session, "_validate", reject_once)
    second = Candidate(1/rate, first.motion, 0)
    proposal = advance.trial(second)
    assert "velocity" in proposal.attempts[0]["failure"]
    assert stream.record is previous
    proposal.commit(second.motion)
    assert stream.record.level == previous.level.finer()
    assert stream.record.samples[0] is previous.samples[0]
    assert stream.record.samples[1][0].q.shape[-1] == 12
    proposal.rollback()
    assert stream.record is previous
    assert len(previous.samples) == 1
    assert not np.any(previous.samples[0][0].q)

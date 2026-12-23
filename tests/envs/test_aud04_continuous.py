"""A04 one-way field trials on the first real settled Newton interval."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench import aud04_continuous as solver
from sensetwin.envs.sim2real_bench.physical_archive import replay
from sensetwin.envs.sim2real_bench.physical_capture import capture
from sensetwin.envs.sim2real_bench.physical_scene import SCRAPE


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    if not wp.is_cuda_available():
        pytest.skip("MJWarp requires CUDA")
    path = tmp_path_factory.mktemp("real_a04") / "drive"
    capture(SCRAPE, path, frames=1)
    return path


@pytest.fixture(scope="module")
def opening(archive):
    with replay(archive) as drive:
        return solver.build(drive), next(iter(drive))


@pytest.fixture(scope="module")
def cuda(archive):
    with replay(archive) as drive:
        return solver.build_cuda(drive)


def test_material_trial(opening):
    session, frame = opening
    part = frame.candidates[0].motion[0]
    trial = solver.Trial(session.model, 0)
    initial = trial.state
    trial.open(part)
    result = trial.step((0., 1 / (session.rate * part.dt)))
    assert len(result.loads) >= 3
    assert all(len(r.cells) >= 16 for r in result.loads.values())
    assert np.linalg.norm(result.exchange.reaction_ns) > 0
    assert abs(result.exchange.residual_j) < 1e-12
    assert abs(sum(result.work[:4])) < 1e-10
    assert result.state.solid.air.energy_j > 0
    assert not initial.solid.air.field.any()
    assert not initial.fields
    _check_replay(trial, part, result)


def _check_replay(trial, part, result):
    new = solver.Trial(trial.model, trial.level)
    new.open(part)
    span = 0., result.state.time / part.dt
    after = new.step(span).state.solid
    reference = result.state.solid
    np.testing.assert_array_equal(after.v, reference.v)
    np.testing.assert_array_equal(after.air.field, reference.air.field)
    assert after.q.size == trial.model.solid.mass.shape[0]


def test_cuda_sheet_exchange_matches_cpu(opening, cuda):
    session, frame = opening
    part = frame.candidates[0].motion[0]
    cpu = session._trials(0)[0]
    gpu = cuda._trials(0)[0]
    initial = gpu.state.solid.air.field
    assert hasattr(initial, "gather")
    for trial in (cpu, gpu):
        trial.open(part)
        solver._integrate(trial, 0., 1 / (session.rate * part.dt), 2)
    assert not np.asarray(initial).any()
    ref = cpu.state.solid.air
    actual = gpu.state.solid.air
    assert actual.energy_j > 0
    np.testing.assert_allclose(actual.energy_j, ref.energy_j, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(actual.field), ref.field,
                               rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(gpu.work, cpu.work, atol=1e-16)
    peaks = solver._peaks(solver.Peaks(), cpu, gpu, session.limits)
    assert max(peaks) < 1e-7


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_unsupported_couple_rolls_back(opening, device):
    original, frame = opening
    session = solver.Advance(original.model, original.origin, device=device)
    first = frame.candidates[0]
    part, = first.motion
    impulses = replace(part.impulses, couple=np.ones_like(
        part.impulses.couple,
    ))
    row = replace(first, motion=(replace(part, impulses=impulses),))
    edited = replace(frame, candidates=(row, *frame.candidates[1:]))
    old = session.openings
    observed = []
    with pytest.raises(solver.Rejected, match="couple") as failed:
        session(edited, lambda t, query: observed.append(t))
    assert not observed
    assert old is session.openings
    assert not session.frames
    assert len(failed.value.history) == session.limits.max_level
    assert all("couple" in item.failure for item in failed.value.history)


def test_clock_across_partition_cuts():
    rate = solver.Advance.rate
    cuts = np.r_[0., .0011, .00111, .00117, 1/30]
    actual = []
    for start, stop in zip(cuts, cuts[1:]):
        dt = stop - start
        knots = solver._knots(start, dt, rate)
        ticks = (start + knots[:-1]*dt)*rate
        actual.extend(np.rint(ticks[abs(ticks - ticks.round()) < 1e-8]))
    np.testing.assert_array_equal(actual, np.arange(rate // 30))


def _affine_trial(level, vertical=0.):
    from types import SimpleNamespace
    from sensetwin.envs.sim2real_bench.aud04_continuous_step import domain

    def field(x, y, z):
        return np.stack((x-y, y, x+z, z+vertical), axis=-1)

    air = domain(level).initial(field)
    solid = SimpleNamespace(q=np.zeros(1), v=np.zeros(1), air=air)
    state = SimpleNamespace(solid=solid)
    return SimpleNamespace(state=state, work=np.zeros(10), verify=dict)


def test_spatial_audit_matches_world_points_and_keeps_velocity_peak():
    limits = solver.Limits()
    report = solver.Evidence(0., 1., 0)
    coarse = _affine_trial(0)
    fine = _affine_trial(1)
    peaks = solver._peaks(report.space_peaks, coarse, fine, limits)
    assert max(peaks) < 1e-9
    shifted = _affine_trial(1, .01)
    peaks = solver._peaks(peaks, coarse, shifted, limits)
    assert peaks.air > 1
    fine.work[4] = .5 * limits.energy_j
    report.space_peaks = solver._peaks(peaks, coarse, fine, limits)
    assert 0 < report.space_peaks.work < 1
    assert report.space_error == peaks.air
    assert not solver._inspect((coarse, coarse, fine), [report], limits)


def _wrench():
    from types import SimpleNamespace
    from sensetwin.envs.sim2real_bench.aud04_continuous_contact import (
        Law, Target,
    )

    # Uniform pressure 3 with gradient 1.5 Pa/m in x over a 2 m square.
    patch = SimpleNamespace(
        bounds=(-1., 1., -1., 1.), center=np.zeros(3), disk=False,
        law=Law(10., 5., (.5, .5)),
    )
    pose = np.vstack(([2., 3., 4.], np.eye(3)))
    force = np.array([1., -2., 12.])
    torque = np.cross(pose[0], force) + [0., -2., .5]
    dt = .125
    target = Target(dt, force*dt, torque*dt, np.zeros(3), 0., (1, 2))
    return patch, pose, target


def test_known_settled_traction():
    from sensetwin.envs.sim2real_bench.aud04_continuous_preload import (
        reconstruct,
    )

    patch, pose, target = _wrench()
    strain = reconstruct(patch, pose, target)
    np.testing.assert_allclose(strain.mean, [-.05, .1, -.3])
    expected = [[0., -.0375, -.15], [.0375, 0., 0.]]
    np.testing.assert_allclose(strain.gradient, expected, atol=1e-15)


@pytest.mark.parametrize("axis", [0, 2])
def test_impossible_settled_moment(axis):
    from sensetwin.envs.sim2real_bench.aud04_continuous_preload import (
        reconstruct,
    )

    patch, pose, target = _wrench()
    bad = replace(target, angular=target.angular + 10*np.eye(3)[axis])
    with pytest.raises(ValueError, match="inadmissible"):
        reconstruct(patch, pose, bad)


def test_settled_history_survives_new_measurement(opening):
    session, frame = opening
    part = frame.candidates[0].motion[0]
    stationary = replace(part.before, twist=np.zeros_like(part.before.twist))
    part = replace(part, before=stationary, after=stationary)
    trial = solver.Trial(session.model, 0)
    trial.open(part)
    initial = trial.state
    assert all(c.stored > 0 for c in initial.fields.values())
    assert session.model.solid.energy(initial.solid) > 0
    tick = 1 / (session.rate * part.dt)
    result = trial.step((0., tick))
    np.testing.assert_allclose(result.state.solid.v, 0., atol=1e-10)
    assert abs(sum(result.work[:4])) < 1e-10
    previous = trial.state
    forces = part.impulses
    changed = replace(forces, linear=forces.linear*2, angular=forces.angular*2)
    trial.open(replace(part, impulses=changed))
    assert trial.state.solid is previous.solid
    for pair, chart in trial.state.fields.items():
        assert chart is previous.fields[pair]


def test_moving_dish_requires_support_work(opening):
    session, frame = opening
    part = frame.candidates[0].motion[0]
    twist = part.after.twist.copy()
    twist[session.model.faces["target"].body, 5] = .001
    moving = replace(part, after=replace(part.after, twist=twist))
    with pytest.raises(ValueError, match="moving dish"):
        solver.Trial(session.model, 0).open(moving)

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
def opening(tmp_path_factory):
    if not wp.is_cuda_available():
        pytest.skip("MJWarp requires CUDA")
    path = tmp_path_factory.mktemp("real_a04") / "drive"
    capture(SCRAPE, path, frames=1)
    with replay(path) as drive:
        return solver.build(drive), next(iter(drive))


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


def test_unsupported_couple_rolls_back(opening):
    session, frame = opening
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

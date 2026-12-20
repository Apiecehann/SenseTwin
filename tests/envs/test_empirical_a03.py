"""Empirical A03 keeps solved loads separate from assumed acoustics."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud03_adapter import FillDrive
from sensetwin.envs.sim2real_bench.aud03_adapter import replay_fill
from sensetwin.envs.sim2real_bench.empirical_a03 import factory, impact
from sensetwin.envs.sim2real_bench.strict_recording import WIDTH
from tests.envs.test_a03_evidence import extract, inventory, summary


def _drive(point):
    model = inventory()
    return impact(point, model, model.bind(), factory(None).grain_radius_m)


def test_budget():
    sand, bead = extract(summary())
    for point in (sand, bead):
        drive = _drive(point)
        assert 0 < drive.work_j < 1 / 60
    assert _drive(sand).work_j < _drive(bead).work_j
    assert _drive(replace(bead, duration=1e-7)).work_j == pytest.approx(1e-7)


@pytest.mark.parametrize("speed,post,shear", [
    (-2, 0, 0), (2, -2, 0), (.02, 0, 0), (2, 0, 3),
])
def test_no_excitation(speed, post, shear):
    sample = summary()
    p = sample.substep_forces.contact_points
    p["relative_velocity_m_s"][:] = (1, 0, speed)
    p["post_relative_velocity_m_s"][:, 2] = post
    p["force_on_body0_world_n"][:, 0] = shear
    assert all(_drive(point) is None for point in extract(sample))


def test_empirical_replay():
    sample = summary()
    model = factory(None)
    p = sample.substep_forces.contact_points
    p["point_world_m"][:] = model.paths[0].center_m
    blocks = []
    drive = FillDrive(inventory(), model, blocks.append, 2)
    drive.capture(sample)
    payload, digest = drive.finish(WIDTH)
    replay = replay_fill(payload, digest, WIDTH, model.reference)
    actual, = replay
    np.testing.assert_array_equal(actual, blocks[0].pressure_pa)
    delay = len(model.paths[0].taps) - 1
    assert np.flatnonzero(actual)[0] == WIDTH // 2 + delay

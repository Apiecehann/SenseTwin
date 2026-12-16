"""Small synthetic arrays exercise completed-step and command boundaries."""

import numpy as np
import pytest
from sensetwin.envs.sim2real_bench.multimodal.bead_data import bead_observations


def fixture():
    series = np.arange(400 * 24).reshape(400, 24).astype(float)
    return dict(
        ticks=np.arange(6) * 2000 // 30,
        command_tick=(np.arange(1, 6) * 2000 + 29) // 30,
        series=series,
        pcm=np.ones(6 * 1600, dtype="<i2"),
        forces=series[:, :2].copy(),
        frames=series[np.rint(np.arange(12) * 2000 / 60).astype(int), :21].copy(),
        joints=series[:6, :7],
        gap=np.full(6, 0.049),
    )


def test_bead_force_is_past_only_and_command_is_next():
    a = fixture()
    t, state, cmd, force = bead_observations(a)
    assert state.shape == (5, 8) and cmd.shape == (5, 3)
    assert np.all(a["ticks"][1:] / 2000 <= t)
    assert np.all(a["command_tick"] / 2000 >= t)
    np.testing.assert_array_equal(cmd[0], a["series"][67, 21:])
    np.testing.assert_array_equal(force[0], a["forces"][:66].mean(0))
    a["forces"][66:] *= 2.0
    updated = bead_observations(a)[-1]
    np.testing.assert_array_equal(updated[0], force[0])
    assert not np.array_equal(updated[1], force[1])


@pytest.mark.parametrize("key", ["frames", "ticks", "command_tick"])
def test_bead_motion_or_clock_mismatch_is_rejected(key):
    a = fixture()
    a[key][1] += 1
    with pytest.raises(ValueError):
        bead_observations(a)

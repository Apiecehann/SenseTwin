"""Synthetic failure and timing guards only. No case files are generated."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.mill_data import mill_observations
from sensetwin.envs.sim2real_bench.multimodal.pipeline import episodes
from sensetwin.envs.sim2real_bench.sim26_registry import resolve_task


def sample():
    cmd = 110
    n = cmd + 96
    b = np.zeros((n, 4))
    b[72 : cmd + 3, 0] = 3.86
    b[72 : cmd + 8, 2:] = 1
    return dict(
        button=b,
        joints=np.arange(7 * n).reshape(n, 7),
        clearance_mm=np.ones(n - 2),
        release_frame=np.array([cmd]),
        pcm=np.zeros(n * 1600, dtype="<i2"),
        state=np.zeros((4 * (n - 72) + 1, 5)),
    )


def test_mill_keeps_next_depression_and_current_button_load_separate():
    trial = sample()
    t, q, action, force = mill_observations(trial)
    np.testing.assert_array_equal(t, np.arange(1, 205) / 30)
    np.testing.assert_array_equal(q[:, :7], trial["joints"][1:-1])
    np.testing.assert_array_equal(action[:, 0], 0.001 * trial["button"][2:, 0])
    np.testing.assert_array_equal(force[:, 0], trial["button"][1:-1, 2])
    assert pilot_layout(resolve_task("A04")) == ("button_displacement", 8, 1, ())


@pytest.mark.parametrize(
    "key,index,value",
    [
        ("button", (117, 3), 0),
        ("button", (118, 3), 1),
        ("button", (75, 2), 0),
        ("button", (112, 0), 1),
        ("button", (113, 0), 3.86),
        ("release_frame", 0, 109),
        ("clearance_mm", 12, 0),
        ("clearance_mm", 13, np.nan),
    ],
)
def test_mill_rejects_misaligned_switch_latency_or_unsolved_pad_overlap(key, index, value):
    trial = sample()
    trial[key][index] = value
    with pytest.raises(ValueError):
        mill_observations(trial)


def test_mill_selects_only_current_listener(tmp_path):
    for key in ("previous.npz", "grinder.npz"):
        (tmp_path / key).touch()
    with pytest.raises(ValueError):
        list(episodes(tmp_path, "A04", 0))
    (tmp_path / "current.npz").touch()
    assert list(episodes(tmp_path, "A04", 0)) == [("case000", tmp_path, tmp_path / "current.npz")]

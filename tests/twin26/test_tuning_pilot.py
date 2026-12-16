"""Array-level guards for the A05 pilot. No case files are generated."""

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.multimodal.archive import pilot_layout
from sensetwin.envs.sim2real_bench.multimodal.kinematic import commands, contacts, tuning_mel
from sensetwin.envs.sim2real_bench.multimodal.pipeline import episodes
from sensetwin.envs.sim2real_bench.multimodal.signals import pre_action_mel
from sensetwin.envs.sim2real_bench.sim26_registry import resolve_task


def test_tuning_uses_next_pose_and_command_without_shaft_or_forces():
    pick = np.tile(np.eye(4), (7, 1, 1))
    pick[:, 0, 3] = np.arange(7)
    track = np.arange(63).reshape(7, 9)
    action = commands(track, pick)
    np.testing.assert_array_equal(action[:, 0], np.arange(2, 7))
    np.testing.assert_array_equal(action[:, 3:7], np.tile([1, 0, 0, 0], (5, 1)))
    np.testing.assert_array_equal(action[:, 7:], track[2:, 3:])
    track[:, :3] = -1
    np.testing.assert_array_equal(action, commands(track, pick))
    assert pilot_layout(resolve_task("A05")) == ("prescribed_tool", 16, 13, (2, 3))


def test_tuning_force_average_includes_contact_free_substeps():
    track = np.zeros((4, 9))
    track[1, 1:3] = [0.5, 0.25]
    track[2, 2] = 0.125
    sub = np.array([[24, 2, 0, 0, 9], [47, 2, 0, 0, 3], [47, 3, 0, 0, 6], [48, 3, 0, 0, 3]], float)
    observed = contacts(sub, track)
    np.testing.assert_array_equal(observed[:, 0], [0, 0, 0, 1])
    np.testing.assert_array_equal(observed[:, 4], sub[:, 4] / 24)
    for column, bad in ((0, 24.5), (0, -1), (1, 1), (2, 13), (4, 0), (4, 8)):
        corrupt = sub.copy()
        corrupt[0, column] = bad
        with pytest.raises(ValueError):
            contacts(corrupt, track)


def test_tuning_first_audio_packet_and_decision_boundary():
    pcm = np.zeros(5 * 1600, dtype="<i2")
    pcm[1024] = 8000  # inside the STFT window, clear of the tapered endpoint
    mel = tuning_mel(pcm)
    np.testing.assert_array_equal(mel, pre_action_mel(pcm.astype("f") / 32768)[1:-1])
    assert not np.array_equal(mel[0], tuning_mel(np.zeros_like(pcm))[0])
    pcm[1600:] = 12000
    updated = tuning_mel(pcm)
    np.testing.assert_array_equal(mel[0], updated[0])
    assert not np.array_equal(mel[1], updated[1])


def test_tuning_trace_selection_ignores_replay_and_rejects_ambiguity(tmp_path):
    (tmp_path / "ukulele.npz").touch()
    original = tmp_path / "trial.npz"
    original.touch()
    assert list(episodes(tmp_path, "A05", 0)) == [("case000", tmp_path, original)]
    (tmp_path / "duplicate").mkdir()
    (tmp_path / "duplicate" / original.name).touch()
    with pytest.raises(ValueError, match="ambiguous"):
        list(episodes(tmp_path, "A05", 0))

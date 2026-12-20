"""CPU checks for strict A05 trace interpretation."""

import numpy as np
import pytest

from tests.envs.audit_a05 import grip_summary, maximum, measure


def test_bilateral_contact_requires_same_step():
    forces = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0.01]])
    report = grip_summary(forces, np.array([1, 1, 1, 0, 1], dtype=bool))
    assert report["clutched_steps"] == 4
    assert report["bilateral_steps"] == 1
    assert report["loss_steps"] == 3
    assert report["longest_loss_s"] == 2 / 240


def test_overlap_separates_hand_from_rest():
    pairs = {
        "/RobotRight/jaw | /Button/pad": 0.0005,
        "/Soundbox/adjacent | /RobotRight/jaw": 0.001,
        "/Soundbox/base | /rest": 0.002,
    }
    assert maximum(pairs, "/Button/") == 0.0005
    assert maximum(pairs, "/Soundbox/", "/Robot") == 0.001


def test_pitch_relative_to_episode_target():
    data = np.sin(2 * np.pi * 415 * np.arange(24000) / 48000)
    result = measure(data, [0, 4723], 415)
    assert result["release_s"] == 0.1
    assert result["cents"] == pytest.approx(0, abs=0.01)

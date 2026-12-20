"""CPU checks for strict A05 trace interpretation."""

import numpy as np
import pytest

from tests.envs.audit_a05 import (
    grip_summary, maximum, measure, nonpad, pick_summary, turns,
)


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


def test_pick_overlap_and_bilateral_steps():
    pairs = {
        "/RobotLeft/finger_grip_pad | /SoftGripPick/grip": 0.001,
        "/RobotLeft/finger | /SoftGripPick/grip": 0.0002,
    }
    assert nonpad(pairs)["max_pick_nonpad_m"] == 0.0002
    loads = np.array([[0.02, 1], [0.01, 1]])
    assert pick_summary(loads)["bilateral_steps"] == 1


def test_turn_backslip_for_decreasing_shaft():
    trace = dict(
        shaft_rad=np.array([1, 0, 0.01, 0.005, -1]),
        clutch=np.array([1, 0, 0, 1], dtype=bool),
        pad_n=np.array([[1, 1], [0, 0], [1, 0], [1, 1]]),
    )
    first, second = turns(trace)
    assert first["peak_backslip_deg"] == np.degrees(0.01)
    assert first["released_s"] == 1 / 240
    assert second["peak_backslip_deg"] == 0

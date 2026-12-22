"""CPU checks for strict A05 trace interpretation."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import strict_audio
from sensetwin.envs.sim2real_bench.aud05_strings import bind_strings
from sensetwin.envs.sim2real_bench.empirical_a05 import instrument
from tests.envs.audit_a05 import (
    Trace, alignment, balance,
    grip_summary, maximum, measure, nonpad, pick_summary, turns,
)
from tests.envs.test_a05_frame import advance_pair, scene
from tests.envs.test_a05_strings import tuning
from tests.envs.test_benchmark_strict_audio import environment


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


def rig():
    ctx = scene("cpu")
    ctx.initial_cents, ctx.target_hz = 20, 415
    ctx.clutched, ctx.gear_parked, ctx.phase = False, True, "ready"
    uk = ctx.scene["ukulele"]
    uk.body_names, uk.joint_names = ["body"], ["shaft"]
    uk.data.body_link_pose_w = ctx.scene["plectrum"].data.root_link_pose_w
    ctx.servo = NS(left=NS(robot=uk), right=NS(robot=uk))
    model = NS(ngeom=2, geom=lambda i: NS(name=("jaw", "/Button/")[i]))
    gaps = NS(geom=torch.tensor([[0, 1]]), dist=torch.zeros(1))
    data = NS(nacon=torch.ones(1), contact=gaps)
    solver = NS(mj_model=model, mjw_data=data)
    ctx.sim = NS(physics_manager=NS(_solver=solver))
    ctx.pair_monitors = {
        key: NS(read=lambda: np.float64(len(ctx.calls)))
        for key in ("peg_left", "peg_right", "pick_left", "pick_right")
    }

    def brake(c, time):
        c.calls.append(time)
        gaps.dist[0] = -0.001 if len(c.calls) == 3 else 0

    ctx.on_contact_substep = brake
    return ctx


def test_audit_frame_against_live(monkeypatch, tmp_path):
    trace = Trace()
    monkeypatch.setattr(strict_audio.Receiver, "append", trace.monitor())
    ctx, direct = rig(), rig()
    env = environment(ctx)
    task = strict_audio.configure(tuning(), trace.start, verify=True)
    assert strict_audio.start(env, ctx, task)
    blocks = []
    live = bind_strings(direct, instrument(direct), blocks.append, retain=True)
    for frame in range(2):
        advance_pair(env, ctx, direct, frame)
        strict_audio.publish(env, ctx)
    recording = strict_audio.finish(ctx, 2)
    assert recording.payload == live.finish(3200)[0]
    path = tmp_path / "poses.npz"
    report = trace.save(path, 2)
    alignment(path, recording.payload)
    assert report["max_button_overlap_m"] == pytest.approx(0.001)
    assert report["frames_balanced"]
    assert report["cumulative_balance_ok"]
    assert report["continuous"]
    check_rows(path, blocks)


def test_quiet_unwinding_after_checkpoint():
    from tests.envs.compare_a05 import energy

    row = np.array([[0., -.25, 0., .125, -.125]])
    assert energy(row, initial=(.125, .125))["cumulative_balance_ok"]
    row[0, 1] = 0.
    assert not energy(row, initial=(.125, .125))["cumulative_balance_ok"]


def check_rows(path, blocks):
    rows = np.array(list(map(balance, blocks))).reshape(2, 8, 5)
    expected = rows[:, -1].copy()
    expected[:, :3] = rows[:, :, :3].sum(axis=1)
    with np.load(path) as poses:
        np.testing.assert_allclose(poses["energy_j"], expected, atol=1e-15)
        for key in ("pad_n", "pick_pad_n"):
            np.testing.assert_array_equal(poses[key][:, 0], np.arange(1, 17))
        np.testing.assert_array_equal(poses["ukulele_q"][:, 0],
                                      poses["shaft_rad"])

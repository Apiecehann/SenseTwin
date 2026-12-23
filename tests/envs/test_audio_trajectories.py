"""Replay measured audio histories without requiring a Newton GPU."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import (
    aud01_pouring,
    aud03_sorting,
    score_aud,
    score_counting,
    score_tuning,
    sim26_tasks_audio,
)
from sensetwin.envs.sim2real_bench.aud01_liquid import Volumes
from sensetwin.envs.sim2real_bench.aud03_sorting import PICK_X, Y, ZONE_X
from sensetwin.envs.sim2real_bench.aud05_sensing import ORIGIN
from sensetwin.envs.sim2real_bench.benchmark_state import BenchTaskContext


class Scene(dict):
    env_origins = torch.tensor([[0., 0., 0.], [2., 2., 0.]])


class Body:
    def __init__(self):
        self.pose = torch.zeros(2, 7)
        self.pose[:, :3] = Scene.env_origins
        self.pose[:, 6] = 1.
        self.data = NS(root_link_pose_w=NS(torch=self.pose))

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.pose[env_ids] = root_pose

    def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
        assert len(env_ids) == len(root_velocity) == 1


def context(n, names, index=1, **params):
    task = sim26_tasks_audio.get_audio_sim26_tasks()[n - 1]
    scene = Scene({name: Body() for name in names})
    return BenchTaskContext(
        task=task, scene=scene, env_id=index, ep_spec=NS(params=params),
        dt=.04, step_idx=0, phase="init", time_s=0., device="cpu",
        pair_forces={}, emit=lambda *args: None, scripted=False,
    )


def move(c, name, xyz):
    pos = torch.tensor(xyz) + c.scene.env_origins[c.env_id]
    c.scene[name].pose[c.env_id, :3] = pos


def test_pouring_measures_continuum_transfer_and_upright_finish(monkeypatch):
    c = context(1, ["kettle", "mug"], pre_fill_ml=2.88)
    move(c, "mug", (.1, 0., 0.))
    water = NS(initial=Volumes(0., 45., 0., 2.88), time=0.)
    water.latest = water.initial

    def liquid(device, kettle, cup, pre):
        assert device == "cpu" and pre == 2.88
        np.testing.assert_allclose(cup, [.1, 0., 0.], atol=1e-6)
        return water

    def advance(kettle, cup, dt):
        water.time += dt
        water.latest = Volumes(water.time, 24., 0., 21.60)

    water.advance = advance
    monkeypatch.setattr(aud01_pouring, "Liquid", liquid)
    tracker = score_aud.make_tracker(c)
    assert not tracker.result(c)[0]
    q = c.scene["kettle"].pose[1, 3:]
    q[:] = torch.tensor([1., 0., 0., 0.])
    c.on_contact_substep(c, .01)
    tracker.after(c)
    assert not tracker.result(c)[0]
    q[:] = torch.tensor([0., 0., 0., 1.])
    tracker.after(c)
    ok, metrics = tracker.result(c)
    assert ok and metrics["retained_ml"] == 21.60
    assert metrics["net_transfer_ml"] == pytest.approx(18.72)


def _jar(monkeypatch):
    names = ["pill_bottle", "steel_cup"] + [f"pill_{i}" for i in range(6)]
    c = context(2, names, n_target=1)
    move(c, "pill_bottle", (.2, 0., .001))
    robot = NS(body_names=[f"fr3_link{i}" for i in range(8)],
               cfg=NS(spawn=NS(usd_path="")))
    c.servo = NS(robot=robot)
    monkeypatch.setattr(score_counting, "visual_hulls",
                        lambda path, names: dict.fromkeys(names))
    calls = []
    c.task.weld_bank.set_enabled = lambda *a, **kw: calls.append(kw)
    tracker = score_aud.make_tracker(c)
    c.dosing_joints = [np.zeros(7)]
    c.hardware_limits = np.tile([-1., 1.], (7, 1))
    c.clearance = {"init": .18}
    c.chain_pos_error = c.chain_angle_error = 0.
    return c, tracker, calls


def test_single_release_and_impact(monkeypatch):
    c, tracker, calls = _jar(monkeypatch)
    q = c.scene["pill_bottle"].pose[1, 3:]
    q[:] = torch.tensor([1., 0., 0., 0.])
    tracker.after(c)
    tracker.after(c)
    i, = c.unpacked
    assert len(calls) == 7
    assert all(row["env_ids"] == [1] for row in calls)
    q[:] = torch.tensor([0., 0., 0., 1.])
    move(c, f"pill_{i}", (0., 0., .01))
    c.pair_forces[f"impact_{i}"] = .001
    tracker.after(c)
    assert not tracker.result(c)[0]
    c.pair_forces[f"impact_{i}"] = .002
    tracker.after(c)
    assert tracker.result(c)[0]
    c.tracking_error[1] = .005
    assert not tracker.result(c)[0]


def test_four_strokes_and_placement(monkeypatch):
    c = context(3, [f"tin_{i}" for i in range(3)], contents=[0, 1, 2])
    monkeypatch.setattr(aud03_sorting, "evidence",
                        lambda *_: {"retained": True})
    tracker = score_aud.make_tracker(c)
    for i, y in enumerate(Y):
        for dy in (0., .026, -.026, .026, -.026):
            move(c, f"tin_{i}", (PICK_X, y + dy, .1))
            tracker.after(c)
        move(c, f"tin_{i}", (ZONE_X, y, .001))
        tracker.after(c)
    assert tracker.result(c)[0]
    move(c, "tin_0", (ZONE_X, Y[1], .001))
    assert not tracker.result(c)[0]


def test_scrape_limit_and_reset():
    c = context(4, ["patty"], index=0, tgt_xy=[0, 0], src_xy=[0, 0],
                rack_xy=[0, 0], patty_xy=[0, 0], hidden_pad_m=.008)
    c.servo = NS(tool_pos=lambda: torch.zeros(2, 3))
    move(c, "patty", (0., 0., .01))
    tracker = score_aud.make_tracker(c)
    c.pair_forces["blade_plate"] = .06
    tracker.after(c)
    c.pair_forces["blade_plate"] = .1
    for _ in range(9):
        tracker.after(c)
    assert not tracker.result(c)[0]
    tracker.after(c)
    assert tracker.result(c)[0]
    c.pair_forces["blade_plate"] = 14.
    tracker.after(c)
    assert not tracker.result(c)[0]
    score_aud.make_tracker(c)
    assert c.scrape_contact_steps == 0


def test_tuning_needs_three_crossings_and_release(monkeypatch):
    t = score_tuning
    c = context(5, ["ukulele", "plectrum"], index=0)
    q = torch.zeros(2, 1)
    uk = c.scene["ukulele"]
    uk.data.joint_pos = NS(torch=q)
    uk.data.joint_pos_target = NS(torch=q.clone())
    uk.set_joint_position_target = lambda target: None
    arm = NS(tool_pos=lambda: torch.ones(2, 3))
    c.servo = NS(left=arm, right=arm)
    c.frame_margin = {"ukulele": 40.}
    monkeypatch.setattr(t, "Framing", lambda c: NS(update=lambda c: None))
    monkeypatch.setattr(t, "mount", lambda c: None)
    monkeypatch.setattr(t, "_reset_shaft", lambda c, uk: None)
    tracker = score_aud.make_tracker(c)
    q[0, 0] = c.shaft_zero
    from sensetwin.envs.sim2real_bench.aud05_law import correction
    travel = correction(t.pitch(tracker.tension, 0.), c.target_hz)
    for k, dx in enumerate((-.01, .01, -.01, .01)):
        if k > 1:
            q[0, 0] = c.shaft_zero + travel
        xyz = ORIGIN + [-t.STRING_X - dx, -t.HOLE_Y - .017,
                          t.STRING_Z - .003]
        move(c, "plectrum", xyz)
        tracker.after(c)
    assert tracker.result(c)[0]
    c.pair_forces["peg_left"] = .02
    tracker.after(c)
    assert not tracker.result(c)[0]
    assert len(c.plucks) == 3


@pytest.mark.parametrize("extra,sign", [(0, 1), (1, -1), (0, -1)])
def test_diagonal_transfer_excludes_only_unreturned_stroke(extra, sign):
    c = context(3, [f"tin_{i}" for i in range(3)])
    tracker = score_aud.make_tracker(c)
    strokes = [0., .026, -.026, .026, -.026, 0.]
    strokes.extend([.026, 0.] * extra)
    for y in strokes:
        move(c, "tin_0", (PICK_X, Y[0] + y, .1))
        tracker.after(c)
    for x, y in ((.006, .012), (.03, .07), (.04, .08)):
        move(c, "tin_0", (PICK_X - x, Y[0] + sign * y, .1))
        tracker.after(c)
    assert len(c.stroke_spans[0]) == 4 + extra


def test_jar_pinch_needs_both_pads_and_releases_on_open(monkeypatch):
    c, tracker, calls = _jar(monkeypatch)
    angle = torch.full((2, 1), .35)
    c.servo.driver_ids = [0]
    c.servo.hand_id = 0
    c.servo.robot.data = NS(
        joint_pos=NS(torch=angle),
        body_link_pose_w=NS(torch=Body().pose[:, None]),
    )
    c.pair_forces = {"left_jar": 2.5, "right_jar": .025}
    tracker.after(c)
    assert len(calls) == 6
    c.pair_forces["right_jar"] = 2.
    tracker.after(c)
    tracker.after(c)
    assert len(calls) == 7
    assert calls[-1]["relative_poses"].shape == (1, 7)
    angle[1, 0] = 0.
    c.pair_forces = {}
    tracker.after(c)
    assert calls[-1] == {"env_ids": [1]}


def test_meshless_gripper_link_does_not_hide_finger(monkeypatch):
    names = ("aloha_gripper_link", "aloha_left_finger_link")
    entity = NS(body_names=names, cfg=NS(spawn=NS(usd_path="")))
    hull = np.zeros((3, 3))
    monkeypatch.setattr(score_tuning, "visual_hulls",
                        lambda path, names: {names[1]: hull})
    shells = score_tuning._shells(entity, names, visible_only=True)
    assert shells == [(1, hull)]
    with pytest.raises(KeyError):
        score_tuning._shells(entity, names)

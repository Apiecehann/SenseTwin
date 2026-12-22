"""Exercise tactile observer transitions with measured-state fixtures."""

import math
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import (
    all_tasks,
    score_box,
    score_cap,
    score_wipe,
    score_zip,
    tac_01_fragile_chip as chip,
)
from sensetwin.envs.sim2real_bench.score_tac import make_tracker
from sensetwin.envs.sim2real_bench.tac_02_automotive_connector import DECK
from sensetwin.envs.sim2real_bench.tac_04_lightbulb_screw import (
    PERCH,
    SEAT,
    _SocketLoad,
)
from sensetwin.envs.sim2real_bench.tac_06_bimanual_zipper import ORIGIN
from sensetwin.envs.sim2real_bench.tac_07_bimanual_damped_box import PARK


class Scene(dict):
    env_origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, -2.0, 0.0]])
    num_envs = 2


def body():
    poses = torch.zeros(2, 7, dtype=torch.double)
    poses[:, :3] = Scene.env_origins
    poses[:, 6] = 1.0

    def write(root_pose, env_ids):
        poses[env_ids] = root_pose

    return NS(
        data=NS(root_link_pose_w=NS(torch=poses)),
        permanent_wrench_composer=Mock(),
        write_root_pose_to_sim_index=write,
    )


def context(i, *names):
    scene = Scene({name: body() for name in names})
    task = next(t for k, t in all_tasks().items() if k.startswith(f"tac_0{i}"))
    task.weld_bank = Mock()
    arm = NS(
        tool_pos=lambda: scene.env_origins + torch.tensor([0.0, 0.0, 0.3]),
        hand_rot=lambda: torch.eye(3).repeat(2, 1, 1),
    )
    arm.left = arm.right = arm
    f = {name: 0.0 for name, *_ in task.contact_pairs}
    return NS(
        scene=scene,
        task=task,
        servo=arm,
        env_id=1,
        dt=0.02,
        pair_forces=f,
        pad_forces={},
        phase="init",
        step_idx=0,
        sim=Mock(),
        device="cpu",
        ep_spec=NS(params={}, variant_id=0),
        pair_monitors={k: Mock() for k in f},
        emit=Mock(),
    )


def pose(c, name, x=0.0, y=0.0, z=0.0, angle=0.0):
    row = c.scene[name].data.root_link_pose_w.torch[c.env_id]
    row[:3] = c.scene.env_origins[c.env_id].double() + row.new_tensor(
        [x, y, z]
    )
    row[5:] = row.new_tensor([math.sin(angle / 2), math.cos(angle / 2)])


def test_chip(monkeypatch):
    c = context(1, *chip.KEYS)
    for name in chip.KEYS:
        pose(c, name, z=0.01)
    c.ep_spec.params.update(
        target_xy=[0.0, 0.0], chip_rest_z_m=0.01, f_crush_n=2.0
    )
    solver = c.sim.physics_manager._solver
    solver.mj_model = NS(
        geom_bodyid=[0, 1, 2],
        neq=2,
        eq_type=[1, 1],
        eq_obj1id=[0, 1],
        eq_obj2id=[1, 2],
    )
    solver.mjw_data.eq_active.numpy.return_value = np.array([[0, 0], [1, 1]])
    c.chip_geom_ids = {key: [i] for i, key in enumerate(chip.KEYS)}
    c.crush_cause = c.crush_time_s = c.release_drop_height_mm = None
    c.chip_crushed = c.touchdown_detected = False
    c.peak_housing_plate_n = c.peak_pad_table_n = c.crush_force_n = 0.0
    c.peak_pinch_n = c.peak_table_chip_n = c.min_q7_margin = 0.0
    c.applied_friction = c.touchdown_force_n = 0.0
    c.on_post_physics = Mock()
    c.on_contact_substep = None
    callbacks = Mock(return_value=(Mock(), None))
    monkeypatch.setattr(chip, "_install_physics", callbacks)
    t = make_tracker(c)
    c.pair_forces.update(
        pad_l_chip=0.34, pad_r_chip=0.34, target_support=0.006
    )
    t.after(c)
    assert not t.result(c)[0]
    c.pair_forces.update(pad_l_chip=0.0, pad_r_chip=0.0)
    t.after(c)
    assert t.result(c)[0]
    c.peak_housing_plate_n = 0.001
    assert not t.result(c)[0]


def test_connector():
    c = context(2, "plug", "guide", "deck")
    t = make_tracker(c)
    c.pair_forces.update(plug_table=0.11)
    t.after(c)
    pose(c, "plug", z=DECK - 0.016)
    c.pair_forces.update(plug_pad=0.1)
    t.after(c)
    c.pair_forces.update(plug_pad=0.0)
    repeat(c, t, 7)
    assert not t.result(c)[0]
    t.after(c)
    assert t.result(c)[0]
    make_tracker(c)
    assert not t.result(c)[0]


def test_wipe(monkeypatch):
    monkeypatch.setattr(score_wipe, "felt", Mock())
    c = context(3, "board", "eraser", *(f"ink_{i}" for i in range(4)))
    t = make_tracker(c)
    assert not t.result(c)[0]
    c.pair_forces["eraser_table"] = 0.11
    c.pair_forces.update(dict.fromkeys(t.keys, 3.0))
    for x in score_wipe.INK_X:
        for j in range(5):
            pose(c, "eraser", x=x + j * 0.0005)
            sample_wipe(c, t)
    assert t.result(c)[0]
    assert c.scene["ink_0"].data.root_link_pose_w.torch[0, 2] == 0.0
    c.pair_forces["wipe"] = 15.01
    t.after(c)
    assert not t.result(c)[0]


def test_bulb():
    c = context(4, "bulb", "socket")
    c.pair_monitors["socket_load"] = Mock(spec=_SocketLoad)
    t = make_tracker(c)
    pose(c, "bulb", z=PERCH)
    c.pair_forces.update(left_bulb=1.0, right_bulb=1.0, gate_load=1.0)
    t.after(c)
    pose(c, "bulb", z=SEAT)
    c.pair_forces.update(gate_load=0.0)
    t.after(c)
    pose(c, "bulb", z=SEAT, angle=-math.pi / 2)
    c.pair_forces.update(stop_load=4.5)
    t.after(c)
    c.pair_forces.update(left_bulb=0.0, right_bulb=0.0)
    repeat(c, t, 8)
    assert t.result(c)[0]
    c.pair_forces["socket_load"] = 10.01
    t.after(c)
    assert not t.result(c)[0]


@pytest.mark.parametrize("load,ok", [(0.015, False), (0.016, True)])
@pytest.mark.parametrize("gap", [[], [0.20]])
def test_card(load, ok, gap):
    c = context(5, "reader", "card")
    t = make_tracker(c)
    pose(c, "card", z=0.1)
    t.after(c)
    c.pair_forces["card_head"] = load
    trace = np.linspace(-0.08, 0.08, 12)
    for y in [*trace[:6], *gap, *trace[6:]]:
        pose(c, "card", -0.004, y, 0.047)
        t.after(c)
    assert not t.result(c)[0]
    pose(c, "card", -0.004, 0.12, 0.047)
    t.after(c)
    assert t.result(c)[0] == (ok and not gap)


def test_zip(monkeypatch):
    c = context(6, "pouch", "slider")
    pose(c, "pouch", *ORIGIN)
    pose(c, "slider", *ORIGIN)
    monkeypatch.setattr(score_zip, "pad_monitors", Mock())
    monkeypatch.setattr(score_zip.Zipper, "stations", Mock())
    t = make_tracker(c)
    c.anchor, c.shear = 1.5, 0.65
    start = np.zeros(3)
    t.advance(c, start, start, 0.0)
    assert c.stage == "breakaway"
    c.shear = 0.66
    t.advance(c, start, start, 0.0)
    t.advance(c, start, start, 0.09)
    c.shear = -0.19
    t.advance(c, start, start, 0.09)
    pose(c, "slider", *(ORIGIN + [0.0, 0.155, 0.0]))
    assert not t.result(c)[0]
    t.advance(c, [0.0, -0.0078, 0.0016], start, 0.08)
    assert t.result(c)[0]
    c.task.weld_bank.set_enabled.assert_called_with(
        "fold", False, env_ids=[1], relative_poses=None
    )


def test_box(monkeypatch):
    c = context(7, "base", "lid")
    monkeypatch.setattr(score_box, "pad_monitors", Mock())
    monkeypatch.setattr(score_box, "normals", lambda c, s: [c.jaw] * 2)
    monkeypatch.setattr(
        score_box, "pad_resultant", lambda c, s: [0, 0, c.force[s]]
    )
    c.force = {"left": 0.0, "right": 0.0}
    c.jaw = 1.8
    t = make_tracker(c)
    repeat(c, t, 11)
    c.force.update(left=-2.0, right=2.0)
    repeat(c, t, 8)
    assert not c.seal_open
    t.after(c)
    pose(c, "lid", z=0.04)
    c.force.update(right=0.5)
    t.after(c)
    c.jaw = 0.0
    pose(c, "lid", *PARK)
    c.pair_forces.update(base_support=1.0, lid_support=1.0)
    repeat(c, t, 8)
    assert t.result(c)[0]
    assert c.max_balanced >= 10


def test_cap(monkeypatch):
    c = context(8, "jar", "cap")
    pose(c, "cap", z=0.11)
    monkeypatch.setattr(score_cap, "pad_monitors", Mock())
    thread = Mock()
    thread.read.return_value = torch.tensor([0.0, 0.2])
    monkeypatch.setattr(
        score_cap, "PairNormalForce", Mock(return_value=thread)
    )
    c.ep_spec.params.update(turns_to_free=0.25)
    t = make_tracker(c)
    t.turn(c, np.array([0.0, 0.0, 0.11, 0.0, 0.0, 0.0, 1.0]), 2.0, 2.0, 0.1)
    assert c.broken and not c.free
    pose(c, "cap", z=0.11 + score_cap.PITCH / 4, angle=1.6)
    t.turn(c, score_cap.relative(c)[0].numpy(), 2.0, 2.0, 0.01)
    assert c.free
    pose(c, "cap", z=0.15)
    t.carry(c, score_cap.relative(c)[0].numpy(), 2.0)
    pose(c, "cap", *score_cap.PARK)
    t.carry(c, score_cap.relative(c)[0].numpy(), 0.0)
    assert t.result(c)[0]
    c.max_clamped_slip = math.radians(16.0)
    assert not t.result(c)[0]


def sample_wipe(c, t):
    t.before(c)
    for key in t.keys:
        c.pair_monitors[key].samples.append(torch.tensor([20.0, 3.0]))
    t.after(c)


def repeat(c, t, count):
    for _ in range(count):
        t.after(c)


def test_fracture_is_local():
    c = context(1)
    bank = c.task.weld_bank
    _, fracture = chip._chip_callbacks(c, bank, c.env_id, 2.0)
    c.pair_forces["pad_l_chip"] = 2.0
    fracture(c, 0.01)
    assert not c.chip_crushed
    c.pair_forces["pad_l_chip"] = 2.001
    fracture(c, 0.02)
    assert c.chip_crushed
    assert bank.set_enabled.call_count == 2
    for call in bank.set_enabled.call_args_list:
        assert call.kwargs["env_ids"] == [1]

"""Packing rejects false completion and preserves other worlds (docs/02-tasks §14.3)."""

from types import SimpleNamespace as N
import math
import pytest
import torch
from tasks.eggs.mdp import packing_state
from tasks.eggs.env import EggCartonEnv
from deps.fk import _offset_points


def asset(pose):
    return N(
        data=N(
            root_link_pose_w=N(torch=pose),
            root_com_vel_w=N(torch=torch.zeros(len(pose), 6)),
        )
    )


def env():
    pockets = ((-0.04, -0.025), (-0.04, 0.025), (0.04, -0.025), (0.04, 0.025))
    scene = {}
    for i, slot in enumerate((1, 3, 0)):
        x, y = pockets[slot]
        scene[f"egg_{i}"] = asset(torch.tensor([[x, y, 0.03, 0.0, 0.0, 0.0, 1.0]]))
    base = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]])
    scene["carton"] = N(
        data=N(
            body_link_pose_w=N(torch=base),
            joint_pos=N(torch=torch.zeros(1, 1)),
            joint_vel=N(torch=torch.zeros(1, 1)),
        )
    )
    return N(
        scene=scene,
        device="cpu",
        num_envs=1,
        carton_body_id=0,
        lid_joint_id=0,
        cfg=N(
            cavity_centers=pockets,
            seat_xy_tolerance=0.021,
            seat_z_range=(0.015, 0.042),
            egg_tilt_max_deg=50.0,
            success_max_object_speed=0.05,
            place_z_offset=0.083,
        ),
    )


def test_three_eggs_in_three_pockets():
    occupied, seated, *_ = packing_state(env())
    assert (occupied.item(), seated.item()) == (3, 3)


@pytest.mark.parametrize(
    "case", ["same_pocket", "too_high", "too_low", "sideways", "moving"]
)
def test_a_missing_seat_cannot_be_masked_by_other_eggs(case):
    e = env()
    egg = e.scene["egg_2"].data
    p = egg.root_link_pose_w.torch
    if case == "same_pocket":
        p[:, :2] = e.scene["egg_0"].data.root_link_pose_w.torch[:, :2]
    elif case == "too_high":
        p[:, 2] = 0.1
    elif case == "too_low":
        p[:, 2] = -0.1
    elif case == "sideways":
        p[:, 3:] = torch.tensor([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    elif case == "moving":
        egg.root_com_vel_w.torch[:, 0] = 0.2
    occupied, seated, *_ = packing_state(e)
    assert occupied.item() < 3 or seated.item() < 3


def test_partial_reset_goal_selection_preserves_other_worlds_and_rotates_offsets():
    e = env()
    e.num_envs = 2
    e.scene["carton"].data.body_link_pose_w.torch = torch.tensor(
        [
            [[1.0, 2.0, 0.0, 0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]],
            [[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        ]
    )
    e._target_slot_torch = torch.tensor([2, 2])
    e._reference_pos_torch = torch.tensor([[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]])
    EggCartonEnv.select_egg(e, 0, [0])
    assert e._target_slot_torch.tolist() == [0, 2]
    torch.testing.assert_close(
        e._reference_pos_torch, torch.tensor([[0.975, 1.96, 0.083], [8.0, 8.0, 8.0]])
    )


def test_recorded_local_tcp_offset_rotates_with_each_link():
    # A quarter-turn about Y maps a local -Z offset to world -X.
    pose = torch.tensor([[1.0, 2.0, 3.0, 0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)]])
    torch.testing.assert_close(
        _offset_points(pose, (0.0, 0.0, -0.0262)), torch.tensor([[0.9738, 2.0, 3.0]])
    )

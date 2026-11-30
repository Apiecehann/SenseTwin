"""Cutting requires local blade contact, not a knife elsewhere (docs/02-tasks §14)."""

from types import SimpleNamespace as N
import math
import pytest
import torch
from tasks.fruit.geometry import CENTROIDS
from tasks.fruit.mdp import cut_candidates, plane_aim


def asset(pose):
    return N(
        data=N(
            root_link_pose_w=N(torch=torch.tensor([pose], dtype=torch.float32)),
            root_com_vel_w=N(torch=torch.zeros(1, 6)),
        )
    )


def scene():
    items = {
        f"piece_{i}": asset((x, y, z + 0.1, 0.0, 0.0, 0.0, 1.0))
        for i, (x, y, z) in enumerate(CENTROIDS)
    }
    e = N(
        scene=items,
        device="cpu",
        num_envs=1,
        edge_local=torch.zeros(1, 3),
        cfg=N(
            blade_alignment_deg=15.0,
            flesh_radius=0.025,
            plane_tolerance=0.006,
            board_top=0.025,
            depth_past_center=0.01,
            food_settle_speed=0.1,
            press_vz_max=0.02,
        ),
    )
    aim = plane_aim(e, 3)[0].tolist()
    items["knife"] = asset((*aim, 0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)))
    items["knife"].data.root_link_pose_w.torch[:, 2] -= 0.011
    return e


def test_a_settled_plane_releases_only_under_an_aligned_press():
    assert cut_candidates(scene()).tolist() == [
        [False, False, False, True, False, False, False]
    ]


@pytest.mark.parametrize(
    "case",
    [
        "far_along_blade",
        "above",
        "below_board",
        "at_center",
        "wrong_angle",
        "rising",
        "moving_food",
        "moving_other_piece",
    ],
)
def test_non_cutting_states_do_not_release(case):
    e = scene()
    p = e.scene["knife"].data.root_link_pose_w.torch
    if case == "far_along_blade":
        p[:, 1] += 0.2
    elif case == "above":
        p[:, 2] += 0.1
    elif case == "at_center":
        p[:, 2] += 0.011
    elif case == "below_board":
        p[:, 2] = 0.0
    elif case == "wrong_angle":
        p[:, 3:] = torch.tensor((0.0, 0.0, 0.0, 1.0))
    elif case == "rising":
        e.scene["knife"].data.root_com_vel_w.torch[:, 2] = 0.1
    elif case == "moving_food":
        e.scene["piece_4"].data.root_com_vel_w.torch[:, 0] = 0.2
    elif case == "moving_other_piece":
        e.scene["piece_0"].data.root_com_vel_w.torch[:, 0] = 0.2
    assert not bool(cut_candidates(e).any())

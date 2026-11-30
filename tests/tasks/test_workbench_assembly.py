"""Seat locks leave clearance for physical constraint relaxation (docs/02-tasks §14.5)."""

from types import SimpleNamespace as N

import torch
import warp as wp

from tasks.ikea.cfg import IkeaTableCfg
from tasks.ikea import mdp


def test_leg_does_not_lock_on_the_acceptance_boundary(monkeypatch):
    cfg = IkeaTableCfg()
    calls = []
    result = []

    def asset(x, y, z):
        return N(
            data=N(
                root_link_pose_w=N(torch=torch.tensor([[x, y, z, 0.0, 0.0, 0.0, 1.0]])),
                root_com_vel_w=N(torch=torch.zeros(1, 6)),
            )
        )

    env = N(
        cfg=cfg,
        num_envs=1,
        device="cpu",
        scene={"tabletop": asset(0.0, 0.0, 0.0)},
        attached=torch.zeros(1, 4, dtype=torch.bool),
        turns=torch.full((1, 4), 10.0),
        last_yaw=torch.zeros(1, 4),
        finger_joint_ids=(0, 1),
        welds=N(set_enabled=lambda *a, **kw: calls.append((a, kw))),
    )
    for index, (x, y) in enumerate(cfg.stud_slots):
        env.scene[f"leg_{index}"] = asset(x, y, cfg.seat_z - 0.000002)
    monkeypatch.setattr(
        mdp, "finish_when_held", lambda env, out, valid: result.append(valid.clone())
    )
    import tasks.mdp.robotiq as gripper

    monkeypatch.setattr(
        gripper,
        "gripper_position_warp",
        lambda env: wp.array(
            [[cfg.gripper_open_q] * 2], dtype=wp.float32, device="cpu"
        ),
    )
    out = wp.zeros(1, dtype=wp.bool, device="cpu")
    mdp.table_success(env, out)
    assert not calls
    assert not bool(env.attached.any())

    # A physically deeper seat engages; a small upward relaxation remains valid.
    for index in range(4):
        env.scene[f"leg_{index}"].data.root_link_pose_w.torch[:, 2] = (
            cfg.seat_z - 0.00012
        )
    mdp.table_success(env, out)
    assert len(calls) == 4
    assert bool(env.attached.all())
    for index in range(4):
        env.scene[f"leg_{index}"].data.root_link_pose_w.torch[:, 2] += 0.000004
    mdp.table_success(env, out)
    assert bool(result[-1].all())
    env.scene["leg_2"].data.root_link_pose_w.torch[:, 2] = cfg.seat_z + 0.000002
    mdp.table_success(env, out)
    assert not bool(result[-1].all())  # The original acceptance limit is unchanged.

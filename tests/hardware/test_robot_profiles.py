"""Robot selection reaches the physical action and sensing path (docs/04-hardware §2)."""

import pytest


def test_flexiv_rebinds_arm_observations_and_composite_contacts():
    from tasks.cube_plate.cfg import CubePlatePlayCfg
    from tasks.robot_binding import bind_robot

    cfg = CubePlatePlayCfg(robot="flexiv_panda")
    bind_robot(cfg)
    bind_robot(cfg)
    assert cfg.actions.arm_action.joint_names == ["joint[1-7]"]
    assert cfg.observations.policy.joint_pos_rel.params["asset_cfg"].joint_names == [
        "joint[1-7]"
    ]
    assert cfg.observations.policy.joint_vel_rel.params["asset_cfg"].joint_names == [
        "joint[1-7]"
    ]
    assert cfg.sensors.entry("contact").bodies == "gripper/panda_rig/panda_.*finger"
    assert cfg.sensors.entry("hand_contact").bodies == "gripper/panda_rig/panda_hand"
    assert "joint4" in cfg.grasp_ready_joint_pos
    assert "panda_joint4" not in cfg.grasp_ready_joint_pos

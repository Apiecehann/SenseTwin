"""Contact-driven closure with the Robotiq pad geometry (docs/02-tasks §14)."""

import pytest
import torch

pytestmark = pytest.mark.slow


def test_robotiq_closes_the_lid_without_losing_the_packed_eggs():
    from control.eggs import EggCartonScriptedController
    from runtime.cfg import InstanceCfg
    from tasks.eggs.cfg import EggCartonCfg
    from tasks.eggs.env import EggCartonEnv
    from tasks.eggs.mdp import packing_state

    cfg = EggCartonCfg(robot="franka_robotiq")
    InstanceCfg(num_envs=1, seed=7, physics_preset="precise").apply(cfg)
    env = EggCartonEnv(cfg)
    try:
        # Recorded packed state immediately after release, still inside the carton.
        # All subsequent motion uses ordinary actuation and a passive hinge.
        q = torch.tensor(Q, dtype=torch.float32, device=env.device)[None]
        env.scene["robot"].write_joint_state_to_sim_index(
            position=q, velocity=torch.zeros_like(q)
        )
        for name, pose in POSES.items():
            obj = env.scene[name]
            obj.write_root_link_pose_to_sim_index(
                root_pose=torch.tensor(pose, dtype=torch.float32, device=env.device)[
                    None
                ]
            )
            obj.write_root_link_velocity_to_sim_index(
                root_velocity=torch.zeros((1, 6), device=env.device)
            )
        env.sim.forward()
        controller = EggCartonScriptedController()
        controller.egg = 3
        for _ in range(1140):
            env.step(controller.act(env))
            if env.episode_log:
                assert env.episode_log[-1]["success"]
                break
        else:
            pytest.fail(
                f"lid did not close and settle: {[x.tolist() for x in packing_state(env)]}"
            )
    finally:
        env.close()


Q = [
    0.09660838544368744,
    0.24528585374355316,
    0.08379986137151718,
    -2.4607529640197754,
    -0.047342587262392044,
    2.7042930126190186,
    1.0058820247650146,
    0.12465749680995941,
    0.00080635747872293,
    0.12550222873687744,
    -0.12375552952289581,
    0.12460355460643768,
    -0.03179096430540085,
    0.09787943959236145,
    -0.047512687742710114,
]
POSES = {
    "egg_0": [
        0.4733383059501648,
        0.147983580827713,
        0.03033587522804737,
        0.11704272031784058,
        0.04812966659665108,
        -0.24122312664985657,
        0.9621829390525818,
    ],
    "egg_1": [
        0.5297949910163879,
        0.1468200981616974,
        0.030079670250415802,
        -0.17309816181659698,
        0.04991922900080681,
        0.015049675479531288,
        0.9835236072540283,
    ],
    "egg_2": [
        0.47445639967918396,
        0.09315396845340729,
        0.029806174337863922,
        -0.03350774571299553,
        0.10232475399971008,
        -0.10553395003080368,
        0.988569438457489,
    ],
    "carton": [0.5, 0.11999999731779099, 0.0, 0.0, 0.0, 0.0, 1.0],
    "robot": [
        3.725290298461914e-09,
        3.4924596548080444e-10,
        -1.4901161193847656e-08,
        0.0,
        0.0,
        0.0,
        1.0,
    ],
}

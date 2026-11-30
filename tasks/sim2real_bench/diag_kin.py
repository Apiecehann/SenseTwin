"""Fast diagnostic of Franka and ALOHA kinematics & IK tracking."""
import math
from typing import Any
import torch
from deps import InteractiveSceneCfg, configclass
from isaaclab.sim import SimulationContext
from isaaclab_experimental.envs.interactive_scene_warp import InteractiveSceneWarp
from tasks.cfg_manipulation import ManipulationTaskCfg
from tasks.sim2real_bench.harness import make_aloha_cfg, make_franka_robotiq_cfg
from tasks.sim2real_bench.servos import AlohaArmServo, FrankaRobotiqServo, aloha_top_down, top_down_franka


def test_franka():
    sim_cfg = ManipulationTaskCfg().sim
    sim_cfg.device = "cuda:0"
    SceneCls = configclass(type("SF", (InteractiveSceneCfg,), {"__annotations__": {"robot": Any}, "robot": make_franka_robotiq_cfg()}))
    sim = SimulationContext(sim_cfg)
    sc = InteractiveSceneWarp(SceneCls(num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False))
    sim.reset()
    sv = FrankaRobotiqServo(sc["robot"], 1.0 / 30.0)
    print("FRANKA bodies:", sc["robot"].body_names)
    print("FRANKA joints:", sc["robot"].joint_names)
    print("FRANKA tool_pos0:", sv.tool_pos()[0].tolist())
    print("FRANKA hand_rot0:\n", sv.hand_rot()[0].cpu().numpy().round(3))
    print("FRANKA q0:", sc["robot"].data.joint_pos.torch[0, sv.arm_ids].tolist())
    print("FRANKA lead:", sv.lead[0].tolist())
    print("FRANKA stiffness:", sc["robot"].data.joint_stiffness.torch[0, sv.arm_ids].tolist())
    print("FRANKA damping:", sc["robot"].data.joint_damping.torch[0, sv.arm_ids].tolist())
    tgt = torch.tensor([0.45, -0.06, 0.05], device="cuda:0")
    rot = top_down_franka(0.0, device="cuda:0")
    for i in range(45):
        sv.command(tgt, rot, 0.03)
        sc.write_data_to_sim()
        for _ in range(8):
            sim.step(render=False)
            sc.update(sim_cfg.dt)
        if i in (0, 10, 25, 44):
            print(f"  step {i:2d}: tool={sv.tool_pos()[0].tolist()} err={float((sv.tool_pos()[0]-tgt).norm()):.4f} z_ax={sv.hand_rot()[0,:,2].tolist()}")
    sim.clear_instance()


def test_aloha():
    sim_cfg = ManipulationTaskCfg().sim
    sim_cfg.device = "cuda:0"
    SceneCls = configclass(type("SA", (InteractiveSceneCfg,), {
        "__annotations__": {"robot_left": Any, "robot_right": Any},
        "robot_left": make_aloha_cfg("{ENV_REGEX_NS}/RobotLeft", (0.48, 0.34, 0.002), -math.pi * 0.5),
        "robot_right": make_aloha_cfg("{ENV_REGEX_NS}/RobotRight", (0.48, -0.34, 0.002), math.pi * 0.5),
    }))
    sim = SimulationContext(sim_cfg)
    sc = InteractiveSceneWarp(SceneCls(num_envs=1, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False))
    sim.reset()
    sc.reset()
    for rn in ("robot_left", "robot_right"):
        art = sc[rn]
        art.write_joint_state_to_sim(art.data.default_joint_pos, art.data.default_joint_vel)
        art.set_joint_position_target(art.data.default_joint_pos)
    sc.write_data_to_sim()
    sim.forward()
    sc.update(0.0)
    svl = AlohaArmServo(sc["robot_left"], 1.0 / 30.0)
    svr = AlohaArmServo(sc["robot_right"], 1.0 / 30.0)
    print("ALOHA left q0:", sc["robot_left"].data.joint_pos.torch[0, svl.arm_ids].tolist())
    print("ALOHA limits:", sc["robot_left"].data.joint_pos_limits.torch[0, svl.arm_ids].tolist())
    print("ALOHA left tool0:", svl.tool_pos()[0].tolist(), "right tool0:", svr.tool_pos()[0].tolist())
    print("ALOHA left hand_rot0:\n", svl.hand_rot()[0].cpu().numpy().round(3))
    tl = torch.tensor([0.48, 0.06, 0.08], device="cuda:0")
    tr = torch.tensor([0.48, -0.06, 0.08], device="cuda:0")
    rl = aloha_top_down("left", 0.0, device="cuda:0")
    rr = aloha_top_down("right", 0.0, device="cuda:0")
    for i in range(60):
        svl.command(tl, rl, 0.03)
        svr.command(tr, rr, 0.03)
        sc.write_data_to_sim()
        for _ in range(8):
            sim.step(render=False)
            sc.update(sim_cfg.dt)
        if i in (0, 15, 35, 59):
            qt = sc['robot_left'].data.joint_pos_target.torch[0, svl.arm_ids].cpu().numpy().round(2).tolist()
            print(f"  step {i:2d}: L={svl.tool_pos()[0].tolist()} errL={float((svl.tool_pos()[0]-tl).norm()):.4f} qL={sc['robot_left'].data.joint_pos.torch[0, svl.arm_ids].cpu().numpy().round(2).tolist()} qt={qt}")
    sim.clear_instance()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "aloha":
        test_aloha()
    else:
        test_franka()

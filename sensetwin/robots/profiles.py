"""Robot names, mounting paths and articulation assembly (docs/sim/physics.md)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sensetwin.robots.franka import FRANKA_GRASP_READY_JOINT_POS, FRANKA_SIDE_READY_JOINT_POS, franka_panda_cfg, franka_panda_scripted_cfg

# Official Franka Research 3 (FR3) grasp-ready joint configuration [rad]
# Verified inside official fr3/joint_limits.yaml:
#   j1:[-2.7437,2.7437], j2:[-1.7837,1.7837], j3:[-2.9007,2.9007],
#   j4:[-3.0421,-0.1518], j5:[-2.8065,2.8065], j6:[0.5445,4.5169], j7:[-3.0159,3.0159]
FR3_GRASP_READY_JOINT_POS: dict[str, float] = {
    f"fr3_joint{i}": float(FRANKA_GRASP_READY_JOINT_POS[f"panda_joint{i}"])
    for i in range(1, 8)
}


@dataclass(frozen=True)
class RobotProfile:
    name: str
    arm_joints: str
    gripper_joints: str
    hand_body: str
    finger_bodies: tuple[str, str]
    hand_prefix: str = ""
    asset_set: str = ""
    asset_layer: str = ""
    home: tuple[float, ...] = ()
    gripper_kind: str = "panda"
    arm_model: str = "panda"

    def _remap_joint_pos(self, joint_pos: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        is_fr3 = self.arm_joints.startswith("fr3_")
        for k, v in joint_pos.items():
            if "finger" in k and self.gripper_kind == "robotiq":
                continue
            if is_fr3 and k.startswith("panda_joint"):
                out["fr3_joint" + k[len("panda_joint") :]] = v
            else:
                out[k] = v
        return out

    def ready_pose(self, approach: str = "top") -> dict[str, float]:
        if self.gripper_kind == "robotiq":
            from sensetwin.robots.robotiq import joint_pose

            if self.home:
                prefix = "fr3_joint" if self.arm_joints.startswith("fr3_") else "joint"
                arm = {f"{prefix}{i}": q for i, q in enumerate(self.home, 1)}
            elif self.arm_joints.startswith("fr3_"):
                arm = dict(FR3_GRASP_READY_JOINT_POS)
            else:
                arm = {
                    k: v
                    for k, v in FRANKA_GRASP_READY_JOINT_POS.items()
                    if "finger" not in k
                }
            return {**arm, **joint_pose()}
        if self.gripper_kind == "aloha":
            from sensetwin.robots.aloha_usd import ARM_JOINTS, ALOHA_READY_QPOS
            if self.home:
                arm = {j: float(q) for j, q in zip(ARM_JOINTS, self.home)}
            else:
                arm = {j: float(ALOHA_READY_QPOS[j]) for j in ARM_JOINTS}
            return {**arm, "aloha_left_finger": 0.036, "aloha_right_finger": 0.036}
        if self.home:
            return {
                **{f"joint{i}": q for i, q in enumerate(self.home, 1)},
                self.gripper_joints: 0.04,
            }
        return dict(
            FRANKA_SIDE_READY_JOINT_POS
            if approach == "side"
            else FRANKA_GRASP_READY_JOINT_POS
        )

    def body_path(self, name: str) -> str:
        return self.hand_prefix + name

    @property
    def tool_local_offset(self):
        return (
            (0.0, 0.0, -0.0262) if self.gripper_kind == "robotiq" else (0.0, 0.0, 0.0)
        )

    def articulation(
        self,
        prim_path: str,
        *,
        scripted: bool,
        gravity_compensated: bool,
        joint_pos: dict[str, float] | None,
    ) -> Any:
        from sensetwin.assets.cache import cache_root
        from sensetwin.assets.registry import require, franka_usd_path
        from sensetwin.sim.backends import ArticulationCfg, ImplicitActuatorCfg, UsdFileCfg
        from sensetwin.sim.backends import UsdPhysicsRigidBodyCfg, MujocoRigidBodyPropertiesCfg

        if not self.asset_set and self.gripper_kind == "panda":
            factory = franka_panda_scripted_cfg if scripted else franka_panda_cfg
            return factory(
                prim_path=prim_path,
                usd_path=franka_usd_path(),
                joint_pos=joint_pos,
                disable_gravity=gravity_compensated,
            )
        if self.gripper_kind == "robotiq":
            arm_key = "fr3" if self.arm_model == "fr3" else self.name.split("_")[0]
            if "xense" in self.name:
                from sensetwin.assets.robot_composites import xense_robot_usd
                layer = xense_robot_usd(arm_key)
            elif "gelsight" in self.name:
                from sensetwin.assets.robot_composites import gelsight_robot_usd
                layer = gelsight_robot_usd(arm_key)
            else:
                from sensetwin.assets.robot_composites import robotiq_robot_usd
                layer = robotiq_robot_usd(arm_key)
        elif self.gripper_kind == "aloha":
            from sensetwin.assets.robot_composites import aloha_robot_usd
            layer = aloha_robot_usd(
                gelsight=("gelsight" in self.name),
                xense=("xense" in self.name),
            )
        else:
            require(self.asset_set, what=self.name)
            layer = str(cache_root() / self.asset_set / self.asset_layer)

        if joint_pos and self.gripper_kind == "robotiq":
            init_joints = {**self.ready_pose(), **self._remap_joint_pos(joint_pos)}
        else:
            init_joints = self._remap_joint_pos(joint_pos) if joint_pos else self.ready_pose()

        return ArticulationCfg(
            prim_path=prim_path,
            spawn=UsdFileCfg(
                usd_path=layer,
                rigid_props=(
                    MujocoRigidBodyPropertiesCfg(gravcomp=1.0)
                    if gravity_compensated
                    else UsdPhysicsRigidBodyCfg()
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_joints),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=[self.arm_joints],
                    stiffness=400.0 if scripted else 80.0,
                    damping=80.0 if scripted else 4.0,
                ),
                "hand": ImplicitActuatorCfg(
                    joint_names_expr=[self.gripper_joints],
                    stiffness=10.0 if self.gripper_kind == "robotiq" else 2000.0,
                    damping=1.0 if self.gripper_kind == "robotiq" else 100.0,
                ),
            },
        )


ROBOTS = {
    "franka_panda": RobotProfile(
        "franka_panda",
        "panda_joint.*",
        "panda_finger.*",
        "panda_hand",
        ("panda_leftfinger", "panda_rightfinger"),
        arm_model="panda",
    ),
    "flexiv_panda": RobotProfile(
        "flexiv_panda",
        "joint[1-7]",
        "panda_finger_joint.*",
        "panda_hand",
        ("panda_leftfinger", "panda_rightfinger"),
        "gripper/panda_rig/",
        "embodied_robots",
        "robobench/robots/assets/composites/rizon4_panda/rizon4_panda.usd",
        (0.0, -0.7, 0.0, 1.5, 0.0, 0.7, 0.0),
        arm_model="flexiv",
    ),
}
# All real-lab Franka + Robotiq 2F-85 profiles use the verified official Franka Research 3 (FR3) model.
ROBOTS["franka_robotiq"] = RobotProfile(
    "franka_robotiq",
    "fr3_joint.*",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    gripper_kind="robotiq",
    arm_model="fr3",
)
ROBOTS["flexiv_robotiq"] = RobotProfile(
    "flexiv_robotiq",
    "joint[1-7]",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    home=(0.0, -0.7, 0.0, 1.5, 0.0, 0.7, 0.0),
    gripper_kind="robotiq",
    arm_model="flexiv",
)
ROBOTS["franka_robotiq_gelsight"] = RobotProfile(
    "franka_robotiq_gelsight",
    "fr3_joint.*",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    gripper_kind="robotiq",
    arm_model="fr3",
)
ROBOTS["franka_robotiq_xense"] = RobotProfile(
    "franka_robotiq_xense",
    "fr3_joint.*",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    gripper_kind="robotiq",
    arm_model="fr3",
)
# Explicit FR3-named aliases pointing to the identical verified FR3+Robotiq composites
ROBOTS["franka_fr3_robotiq"] = RobotProfile(
    "franka_fr3_robotiq",
    "fr3_joint.*",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    gripper_kind="robotiq",
    arm_model="fr3",
)
ROBOTS["franka_fr3_robotiq_gelsight"] = RobotProfile(
    "franka_fr3_robotiq_gelsight",
    "fr3_joint.*",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    gripper_kind="robotiq",
    arm_model="fr3",
)
ROBOTS["franka_fr3_robotiq_xense"] = RobotProfile(
    "franka_fr3_robotiq_xense",
    "fr3_joint.*",
    ".*_driver_joint",
    "base",
    ("left_pad", "right_pad"),
    gripper_kind="robotiq",
    arm_model="fr3",
)
ROBOTS["aloha_vx300s"] = RobotProfile(
    "aloha_vx300s",
    "aloha_(waist|shoulder|elbow|forearm_roll|wrist_angle|wrist_rotate)",
    "aloha_(left|right)_finger",
    "aloha_gripper_base",
    ("aloha_left_finger_link", "aloha_right_finger_link"),
    home=(0.0, -0.96, 1.16, 0.0, -0.30, 0.0),
    gripper_kind="aloha",
    arm_model="aloha",
)
ROBOTS["aloha_vx300s_gelsight"] = RobotProfile(
    "aloha_vx300s_gelsight",
    "aloha_(waist|shoulder|elbow|forearm_roll|wrist_angle|wrist_rotate)",
    "aloha_(left|right)_finger",
    "aloha_gripper_base",
    ("aloha_left_finger_link", "aloha_right_finger_link"),
    home=(0.0, -0.96, 1.16, 0.0, -0.30, 0.0),
    gripper_kind="aloha",
    arm_model="aloha",
)
ROBOTS["aloha_vx300s_xense"] = RobotProfile(
    "aloha_vx300s_xense",
    "aloha_(waist|shoulder|elbow|forearm_roll|wrist_angle|wrist_rotate)",
    "aloha_(left|right)_finger",
    "aloha_gripper_base",
    ("aloha_left_finger_link", "aloha_right_finger_link"),
    home=(0.0, -0.96, 1.16, 0.0, -0.30, 0.0),
    gripper_kind="aloha",
    arm_model="aloha",
)


def robot_profile(name: str = "franka_panda") -> RobotProfile:
    try:
        return ROBOTS[name]
    except KeyError:
        raise ValueError(
            f"unknown robot {name!r}; available: {', '.join(ROBOTS)}"
        ) from None


# Flexiv Rizon 4 (7-DoF adaptive robot) + Robotiq 2F-85 / GelSight Mini / XenseWS profiles
ROBOTS["flexiv_rizon4"] = RobotProfile(
    "flexiv_rizon4",
    "joint[1-7]",
    "finger_joint",
    "robotiq_base_link",
    ("left_inner_finger_pad", "right_inner_finger_pad"),
    home=(0.0, -0.698, 0.0, 1.571, 0.0, 0.698, 0.0),
    gripper_kind="robotiq",
    arm_model="franka",
)
ROBOTS["flexiv_rizon4_gelsight"] = RobotProfile(
    "flexiv_rizon4_gelsight",
    "joint[1-7]",
    "finger_joint",
    "robotiq_base_link",
    ("left_inner_finger_pad", "right_inner_finger_pad"),
    home=(0.0, -0.698, 0.0, 1.571, 0.0, 0.698, 0.0),
    gripper_kind="robotiq",
    arm_model="franka",
)
ROBOTS["flexiv_rizon4_xense"] = RobotProfile(
    "flexiv_rizon4_xense",
    "joint[1-7]",
    "finger_joint",
    "robotiq_base_link",
    ("left_inner_finger_pad", "right_inner_finger_pad"),
    home=(0.0, -0.698, 0.0, 1.571, 0.0, 0.698, 0.0),
    gripper_kind="robotiq",
    arm_model="franka",
)

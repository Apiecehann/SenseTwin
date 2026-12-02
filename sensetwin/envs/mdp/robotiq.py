"""Half-width commands and feedback for the Robotiq linkage (docs/02-tasks §14)."""

import math
import warp as wp
from sensetwin.sim.backends import configclass
from sensetwin.envs.mdp.actions import GripperWidthAction, GripperWidthActionCfg


@wp.kernel
def _widths_to_angles(
    width: wp.array(dtype=wp.float32, ndim=2), angle: wp.array(dtype=wp.float32, ndim=2)
):
    i, j = wp.tid()
    ratio = wp.clamp((width[i, j] - 0.0057) / 0.0574891294, -1.0, 1.0)
    angle[i, j] = wp.clamp(wp.acos(ratio) - 0.8716037370732271, 0.0, 0.8)


@wp.kernel
def _angles_to_widths(
    q: wp.array(dtype=wp.float32, ndim=2),
    ids: wp.array(dtype=wp.int32),
    feedback: wp.array(dtype=wp.float32, ndim=2),
):
    i, j = wp.tid()
    k = ids[j]
    feedback[i, k] = 0.0057 + 0.037 * wp.cos(q[i, k]) - 0.044 * wp.sin(q[i, k])


class RobotiqWidthAction(GripperWidthAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._angles = wp.zeros_like(self._processed_actions)

    def apply_actions(self):
        wp.launch(
            _widths_to_angles,
            dim=(self.num_envs, self._num_joints),
            inputs=[self._processed_actions, self._angles],
            device=self.device,
        )
        self._asset.set_joint_position_target_index(
            target=self._angles, joint_ids=self._joint_ids_wp
        )


@configclass
class RobotiqWidthActionCfg(GripperWidthActionCfg):
    class_type: type | str = "sensetwin.envs.mdp.robotiq:RobotiqWidthAction"


def gripper_position_warp(env):
    robot = env.scene["robot"]
    if (
        not getattr(env, "robot_profile", None)
        or env.robot_profile.gripper_kind == "panda"
    ):
        return robot.data.joint_pos.warp
    if not hasattr(env, "_gripper_feedback"):
        env._gripper_feedback = wp.zeros_like(robot.data.joint_pos.warp)
    wp.launch(
        _angles_to_widths,
        dim=(env.num_envs, len(env.finger_joint_ids)),
        inputs=[
            robot.data.joint_pos.warp,
            env.finger_joint_ids_wp,
            env._gripper_feedback,
        ],
        device=env.device,
    )
    return env._gripper_feedback

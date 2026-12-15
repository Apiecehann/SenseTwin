"""Joint-space actuation of a Cartesian pose target (docs/06-control §7)."""

import torch

from sensetwin.robots.kinematics import finger_tool_point, orientation_error, quat_to_matrix, servo_lead_factor, solve_position_step
from sensetwin.robots.gravity import gravity_command_offset
from sensetwin.robots.profiles import robot_profile


class PoseServo:
    def __init__(
        self, env, *, max_tool_step=None, max_joint_step=0.06, gain=0.6
    ):
        self.max_tool_step = max_tool_step
        self.max_joint_step = max_joint_step
        self.gain = gain
        self.lead_scale = 1.0
        self.profile = robot_profile(env.cfg.robot)
        robot = env.scene["robot"]
        self.joints = tuple(env.arm_joint_ids)
        self.tool = finger_tool_point(robot, self.profile.finger_bodies)
        if self.profile.gripper_kind == "robotiq":
            from dataclasses import replace

            self.tool = replace(self.tool, local_offset=self.profile.tool_local_offset)
        self.hand = env.ee_body_id
        self.lead = servo_lead_factor(
            robot.data.joint_stiffness.torch[:, list(self.joints)],
            robot.data.joint_damping.torch[:, list(self.joints)],
            env.cfg.sim.dt * env.cfg.decimation,
        )
        self.body_offset = 0 if int(getattr(robot, "num_base_dofs", 0) or 0) else 1
        self.gravity = abs(float(env.cfg.sim.gravity[2]))

    def position(self, env):
        return self.tool.position(env.scene["robot"].data.body_link_pose_w.torch)

    def rotation(self, env):
        return quat_to_matrix(
            env.scene["robot"].data.body_link_pose_w.torch[:, self.hand, 3:]
        )

    def act(self, env, target, rotation, width):
        robot = env.scene["robot"]
        poses = robot.data.body_link_pose_w.torch
        jac = robot.data.body_link_jacobian_w.torch
        columns = list(self.joints)
        q = robot.data.joint_pos.torch[:, columns]
        default = robot.data.default_joint_pos.torch[:, columns]
        dq = solve_position_step(
            self.tool.position(poses),
            self.tool.linear_jacobian(jac, columns, poses),
            target,
            q_current=q,
            q_rest=default,
            posture_gain=0.005,
            damping=0.025,
            gain=self.gain,
            max_joint_step=self.max_joint_step,
            orientation_error=orientation_error(self.rotation(env), rotation),
            angular_jacobian=self.tool.angular_jacobian(jac, columns),
            orientation_weight=0.3,
            max_tool_step=self.max_tool_step,
        )
        masses = robot.data.body_mass.torch.reshape(env.num_envs, -1)
        qtarget = (
            q
            + self.lead * self.lead_scale * dq
            + gravity_command_offset(
                robot.data.body_com_jacobian_w.torch,
                masses,
                robot.data.joint_stiffness.torch,
                columns,
                gravity=self.gravity,
                body_offset=self.body_offset,
            )
        )
        limits = robot.data.joint_pos_limits.torch[:, columns]
        qtarget = qtarget.clamp(limits[:, :, 0] + 0.01, limits[:, :, 1] - 0.01)
        action = torch.zeros(
            (env.num_envs, env.action_manager.total_action_dim), device=env.device
        )
        action[:, : len(columns)] = env.arm_channel_actions(qtarget)
        closed, opened = env.cfg.gripper_closed_q, env.cfg.gripper_open_q
        action[:, -1] = max(
            -1.0, min(1.0, 2 * (width - closed) / (opened - closed) - 1)
        )
        return action


def upright_grasp_target(servo, env, body, xy, yaw, press):
    """Map a desired upright object pose through the measured grasp transform."""
    current = quat_to_matrix(body[:, 3:])
    goal = torch.zeros_like(current)
    c, s = torch.cos(yaw), torch.sin(yaw)
    goal[:, 0, 0] = c
    goal[:, 0, 1] = -s
    goal[:, 1, 0] = s
    goal[:, 1, 1] = c
    goal[:, 2, 2] = 1.0
    correction = goal @ current.transpose(1, 2)
    offset = servo.position(env) - body[:, :3]
    point = body[:, :3] + torch.einsum("nij,nj->ni", correction, offset)
    point[:, :2] += xy - body[:, :2]
    point[:, 2] -= press
    return point, correction @ servo.rotation(env)


def wrist_near_limit(env, margin=0.25):
    """Whether any world's last arm joint has less than margin radians of travel."""
    robot = env.scene["robot"]
    joint = env.arm_joint_ids[-1]
    q = robot.data.joint_pos.torch[:, joint]
    limits = robot.data.joint_pos_limits.torch[:, joint]
    return bool(((q - limits[:, 0] < margin) | (limits[:, 1] - q < margin)).any())


def grasp_surface_width(env):
    """Largest measured jaw half-width, in metres for either gripper profile."""
    q = env.scene["robot"].data.joint_pos.torch[:, env.finger_joint_ids]
    if robot_profile(env.cfg.robot).gripper_kind == "robotiq":
        from sensetwin.robots.robotiq import width_for_angle

        q = width_for_angle(q)
    return float(q.max())


def regrip_width(opened, closed, surface, tick, *, free_step=0.0005):
    """Cross empty space at the stated rate, then press at 0.05 mm/step."""
    near = min(opened, max(closed, surface + 0.001))
    free_steps = (opened - near) / free_step
    if tick < free_steps:
        return opened - tick * free_step
    return max(closed, near - (tick - free_steps) * 0.00005)


def axial_grasp_target(body, rotation, height):
    """Centre the open hand along a tilted shaft without commanding the shaft."""
    axis = quat_to_matrix(body[:, 3:])[:, :, 2]
    z = -axis
    x = rotation[:, :, 0]
    x = x - (x * z).sum(-1, keepdim=True) * z
    x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    y = torch.cross(z, x, dim=-1)
    return body[:, :3] + axis * height[:, None], torch.stack((x, y, z), dim=-1)


def held_pose_target(servo, env, body, position, rotation):
    """Translate an observed held-tool error into an arm pose target."""
    current = quat_to_matrix(body[:, 3:])
    correction = rotation @ current.transpose(1, 2)
    offset = servo.position(env) - body[:, :3]
    return position + torch.einsum(
        "nij,nj->ni", correction, offset
    ), correction @ servo.rotation(env)


def captured_upright_target(body, xy, yaw, offset, relative_rotation, press):
    """Rotate one captured grasp about the upright body axis without integrating slip."""
    rotation = torch.zeros_like(relative_rotation)
    c, s = torch.cos(yaw), torch.sin(yaw)
    rotation[:, 0, 0] = c
    rotation[:, 0, 1] = -s
    rotation[:, 1, 0] = s
    rotation[:, 1, 1] = c
    rotation[:, 2, 2] = 1.0
    position = body[:, :3].clone()
    position[:, :2] = xy
    position[:, 2] -= press
    return position + torch.einsum(
        "nij,nj->ni", rotation, offset
    ), rotation @ relative_rotation

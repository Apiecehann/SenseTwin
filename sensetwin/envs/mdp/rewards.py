"""Reward terms for manipulation tasks.

Shaping is dense and staged (reach → grasp/lift → place), because success is a sparse relational predicate. The
success condition itself is *not* a reward term: it lives in :mod:`tasks.mdp.terminations` and in the pure
reference implementation, so training reward and evaluation success stay separate (Module 02, §T6).

All terms are pure warp and capture-safe; see :mod:`tasks.mdp.state` for the environment-owned arrays. Object poses are
read live from the scene's objects through ``env.object_pose_warps()`` and selected by slot inside the kernel.
"""

from __future__ import annotations

import warp as wp

from sensetwin.sim.backends import SceneEntityCfg
import sensetwin.envs.mdp.state as st
from sensetwin.envs.mdp.robotiq import gripper_position_warp

__all__ = [
    "object_to_goal_exp",
    "grasp_bonus",
    "lift_object",
    "reach_object_exp",
    "success_bonus",
    "upright_object",
]


@wp.kernel
def _reach_object_exp_kernel(
    body_pos_w: wp.array(dtype=wp.vec3f, ndim=2),
    ee_body_id: int,
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    std: float,
    out: wp.array(dtype=wp.float32),
):
    """Exponential kernel on the end-effector-to-object distance."""
    i = wp.tid()
    ee = body_pos_w[i, ee_body_id]
    target = wp.transform_get_translation(st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i]))
    dx = ee[0] - target[0]
    dy = ee[1] - target[1]
    dz = ee[2] - target[2]
    d2 = dx * dx + dy * dy + dz * dz
    out[i] = wp.exp(-d2 / (std * std))


@wp.kernel
def _object_to_goal_exp_kernel(
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    reference_reset_pos_w: wp.array(dtype=wp.float32, ndim=2),
    side_sign: wp.array(dtype=wp.float32),
    goal_gap: float,
    std: float,
    out: wp.array(dtype=wp.float32),
):
    """Exponential kernel on the object-to-goal distance, relative to the reference object."""
    i = wp.tid()
    target = wp.transform_get_translation(st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i]))
    ref = reference_reset_pos_w[i]
    gx = ref[0]
    gy = ref[1] + side_sign[i] * goal_gap
    gz = ref[2]
    dx = target[0] - gx
    dy = target[1] - gy
    dz = target[2] - gz
    d2 = dx * dx + dy * dy + dz * dz
    out[i] = wp.exp(-d2 / (std * std))


@wp.kernel
def _lift_object_kernel(
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    table_height: float,
    min_height: float,
    out: wp.array(dtype=wp.float32),
):
    """Normalised lift height above the table, clipped to ``[0, 1]``."""
    i = wp.tid()
    z = wp.transform_get_translation(st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i]))[2]
    out[i] = wp.min(wp.max((z - table_height) / min_height, 0.0), 1.0)


@wp.kernel
def _upright_object_kernel(
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    threshold: float,
    out: wp.array(dtype=wp.float32),
):
    """Positive part of the upright score above the success threshold, normalised to ``[0, 1]``."""
    i = wp.tid()
    target = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i])
    score = st.upright_score(wp.transform_get_rotation(target))
    out[i] = wp.min(wp.max((score - threshold) / (1.0 - threshold), 0.0), 1.0)


@wp.kernel
def _grasp_bonus_kernel(
    body_pos_w: wp.array(dtype=wp.vec3f, ndim=2),
    ee_body_id: int,
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    joint_pos: wp.array(dtype=wp.float32, ndim=2),
    finger_ids: wp.array(dtype=wp.int32),
    closed_q: float,
    open_q: float,
    closed_threshold: float,
    max_distance: float,
    out: wp.array(dtype=wp.float32),
):
    """Rewards a closed gripper while it is next to the target object."""
    i = wp.tid()
    span = open_q - closed_q
    ratio = float(0.0)
    for k in range(finger_ids.shape[0]):
        r = (joint_pos[i, finger_ids[k]] - closed_q) / span
        ratio += wp.min(wp.max(r, 0.0), 1.0)
    ratio = ratio / float(finger_ids.shape[0])

    ee = body_pos_w[i, ee_body_id]
    target = wp.transform_get_translation(st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i]))
    dx = ee[0] - target[0]
    dy = ee[1] - target[1]
    dz = ee[2] - target[2]
    near = (dx * dx + dy * dy + dz * dz) <= (max_distance * max_distance)
    closed = ratio <= closed_threshold
    out[i] = wp.where(near and closed, 1.0, 0.0)


@wp.kernel
def _success_bonus_kernel(
    first_success_step: wp.array(dtype=wp.int32),
    bonus: float,
    out: wp.array(dtype=wp.float32),
):
    """Pays a bonus on the steps after success has latched."""
    i = wp.tid()
    out[i] = wp.where(first_success_step[i] >= 0, bonus, 0.0)


def reach_object_exp(env, out, std: float = 0.10, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Exponential reward on the end-effector-to-object distance.

    Args:
        env: Environment.
        out: Reward buffer, shape ``(num_envs,)``.
        std: Distance scale [m] at which the reward decays by ``1/e``.
        robot_cfg: Robot asset.
    """
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_reach_object_exp_kernel,
        dim=env.num_envs,
        inputs=[
            robot.data.body_link_pos_w.warp,
            int(env.ee_body_id),
            *env.object_pose_warps(),
            env.target_slot_wp,
            float(std),
            out,
        ],
        device=env.device,
    )


def object_to_goal_exp(env, out, std: float = 0.10, goal_gap: float = 0.10) -> None:
    """Exponential reward on the object-to-goal distance.

    Args:
        env: Environment.
        out: Reward buffer, shape ``(num_envs,)``.
        std: Distance scale [m].
        goal_gap: Lateral offset of the goal from the reference object [m].
    """
    wp.launch(
        kernel=_object_to_goal_exp_kernel,
        dim=env.num_envs,
        inputs=[
            *env.object_pose_warps(),
            env.target_slot_wp,
            env.reference_reset_pos_wp,
            env.side_sign_wp,
            float(goal_gap),
            float(std),
            out,
        ],
        device=env.device,
    )


def lift_object(env, out, table_height: float = 0.0, min_height: float = 0.12) -> None:
    """Rewards lifting the object off the table.

    Args:
        env: Environment.
        out: Reward buffer, shape ``(num_envs,)``.
        table_height: Table surface height in the world [m].
        min_height: Height at which the reward saturates [m].
    """
    wp.launch(
        kernel=_lift_object_kernel,
        dim=env.num_envs,
        inputs=[*env.object_pose_warps(), env.target_slot_wp, float(table_height), float(min_height), out],
        device=env.device,
    )


def upright_object(env, out, threshold: float = 0.95) -> None:
    """Rewards keeping the object upright.

    Args:
        env: Environment.
        out: Reward buffer, shape ``(num_envs,)``.
        threshold: Upright score above which the reward becomes positive [-].
    """
    wp.launch(
        kernel=_upright_object_kernel,
        dim=env.num_envs,
        inputs=[*env.object_pose_warps(), env.target_slot_wp, float(threshold), out],
        device=env.device,
    )


def grasp_bonus(
    env,
    out,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    closed_q: float = 0.0,
    open_q: float = 0.04,
    closed_threshold: float = 0.25,
    max_distance: float = 0.06,
) -> None:
    """Rewards a closed gripper while it is next to the target object.

    Args:
        env: Environment.
        out: Reward buffer, shape ``(num_envs,)``.
        robot_cfg: Robot asset.
        closed_q: Gripper joint value when fully closed.
        open_q: Gripper joint value when fully open.
        closed_threshold: Opening ratio below which the gripper counts as closed [-].
        max_distance: Distance within which the gripper counts as next to the object [m].
    """
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_grasp_bonus_kernel,
        dim=env.num_envs,
        inputs=[
            robot.data.body_link_pos_w.warp,
            int(env.ee_body_id),
            *env.object_pose_warps(),
            env.target_slot_wp,
            gripper_position_warp(env),
            env.finger_joint_ids_wp,
            float(closed_q),
            float(open_q),
            float(closed_threshold),
            float(max_distance),
            out,
        ],
        device=env.device,
    )


def success_bonus(env, out, bonus: float = 1.0) -> None:
    """Pays a bonus once the episode has latched success.

    Args:
        env: Environment.
        out: Reward buffer, shape ``(num_envs,)``.
        bonus: Bonus value [-].
    """
    wp.launch(
        kernel=_success_bonus_kernel,
        dim=env.num_envs,
        inputs=[env.first_success_step_wp, float(bonus), out],
        device=env.device,
    )

"""Termination terms for manipulation tasks.

There are two success predicates, one per :attr:`tasks.spec.SuccessSpec.kind`, and each is the on-device twin of a pure
reference implementation that its parity test compares it against:

* ``task_success`` — ``move_relative``: the object placed *relative to* a reference object, on a commanded side. Its twin
  is :func:`tasks.move_cup.success.move_cup_success`.
* ``place_on_plate`` — ``place_absolute``: the object placed *inside* a region, which for the cube-in-plate task is the
  plate's own footprint. Its twin is :func:`tasks.cube_plate.success.place_on_plate_success`.

Both are **hold-based latches**: success is latched the first time the predicate has held continuously for ``hold_steps``,
then stays latched for the rest of the episode. The two counters (``success_hold_wp``, ``first_success_step_wp``) and
``step_count_wp`` live on the environment, are pre-allocated, and are shared by whichever predicate the task config
selected — a task runs one of them, so one set of counters is all there is.

All terms are pure warp and capture-safe; see :mod:`tasks.mdp.state` for the environment-owned arrays. Object poses and
velocities are read live from the scene's objects through ``env.object_pose_warps()`` / ``env.object_vel_warps()``.
"""

from __future__ import annotations

import warp as wp

from sensetwin.sim.backends import SceneEntityCfg
import sensetwin.envs.mdp.state as st
from sensetwin.envs.mdp.robotiq import gripper_position_warp

__all__ = ["object_dropped", "place_on_plate", "task_success"]


@wp.kernel
def _task_success_kernel(
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    object_vel_a: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_vel_b: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_vel_c: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    joint_pos: wp.array(dtype=wp.float32, ndim=2),
    finger_ids: wp.array(dtype=wp.int32),
    target_slot: wp.array(dtype=wp.int32),
    reference_slot: wp.array(dtype=wp.int32),
    side_sign: wp.array(dtype=wp.float32),
    closed_q: float,
    open_q: float,
    x_tolerance: float,
    table_height_tolerance: float,
    upright_threshold: float,
    min_side_gap: float,
    gripper_open_ratio: float,
    max_speed: float,
    hold_steps: int,
    hold_counter: wp.array(dtype=wp.int32),
    first_success_step: wp.array(dtype=wp.int32),
    step_count: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.bool),
):
    """Evaluates the move-cup predicate and advances the hold latch."""
    i = wp.tid()
    step_count[i] = step_count[i] + 1

    target = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, target_slot[i])
    reference = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, reference_slot[i])
    t_pos = wp.transform_get_translation(target)
    t_quat = wp.transform_get_rotation(target)
    r_pos = wp.transform_get_translation(reference)

    on_table = wp.abs(t_pos[2] - r_pos[2]) <= table_height_tolerance
    upright = st.upright_score(t_quat) > upright_threshold
    on_side = side_sign[i] * (t_pos[1] - r_pos[1]) > min_side_gap
    x_aligned = wp.abs(t_pos[0] - r_pos[0]) <= x_tolerance

    span = open_q - closed_q
    ratio = float(0.0)
    for k in range(finger_ids.shape[0]):
        r = (joint_pos[i, finger_ids[k]] - closed_q) / span
        ratio += wp.min(wp.max(r, 0.0), 1.0)
    ratio = ratio / float(finger_ids.shape[0])
    released = ratio >= gripper_open_ratio

    target_vel = st.select_object_velocity(object_vel_a, object_vel_b, object_vel_c, i, target_slot[i])
    stable = st.spatial_linear_speed(target_vel) <= max_speed

    predicate = on_table and upright and on_side and x_aligned and released and stable

    if first_success_step[i] < 0:
        if predicate:
            hold_counter[i] = hold_counter[i] + 1
            if hold_counter[i] >= hold_steps:
                first_success_step[i] = step_count[i]
        else:
            hold_counter[i] = 0

    out[i] = first_success_step[i] >= 0


@wp.kernel
def _object_dropped_kernel(
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    env_origins: wp.array(dtype=wp.vec3f),
    min_height: float,
    workspace_half_extent: float,
    out: wp.array(dtype=wp.bool),
):
    """Flags an object that left the table or the workspace (both in the environment-local frame)."""
    i = wp.tid()
    p = wp.transform_get_translation(st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i]))
    origin = env_origins[i]
    local_z = p[2] - origin[2]
    local_x = p[0] - origin[0]
    local_y = p[1] - origin[1]
    below = local_z < min_height
    outside = wp.abs(local_x) > workspace_half_extent or wp.abs(local_y) > workspace_half_extent
    out[i] = below or outside


def task_success(
    env,
    out,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    closed_q: float = 0.0,
    open_q: float = 0.04,
    x_tolerance: float = 0.030,
    table_height_tolerance: float = 0.010,
    upright_threshold: float = 0.95,
    min_side_gap: float = 0.050,
    gripper_open_ratio: float = 0.90,
    max_speed: float = 0.05,
    hold_steps: int = 30,
) -> None:
    """Latching success termination, mirroring :func:`tasks.move_cup.success.move_cup_success`.

    Args:
        env: Environment.
        out: Termination buffer, shape ``(num_envs,)``, dtype ``bool``.
        robot_cfg: Robot asset.
        closed_q: Gripper joint value when fully closed.
        open_q: Gripper joint value when fully open.
        x_tolerance: Maximum ``|target.x - reference.x|`` [m].
        table_height_tolerance: Maximum ``|target.z - reference.z|`` [m].
        upright_threshold: Minimum upright score [-].
        min_side_gap: Minimum signed lateral gap beyond the reference object [m].
        gripper_open_ratio: Minimum gripper opening ratio at success [-].
        max_speed: Maximum object speed to count as settled [m/s].
        hold_steps: Consecutive steps the predicate must hold to latch [-].
    """
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_task_success_kernel,
        dim=env.num_envs,
        inputs=[
            *env.object_pose_warps(),
            *env.object_vel_warps(),
            gripper_position_warp(env),
            env.finger_joint_ids_wp,
            env.target_slot_wp,
            env.reference_slot_wp,
            env.side_sign_wp,
            float(closed_q),
            float(open_q),
            float(x_tolerance),
            float(table_height_tolerance),
            float(upright_threshold),
            float(min_side_gap),
            float(gripper_open_ratio),
            float(max_speed),
            int(hold_steps),
            env.success_hold_wp,
            env.first_success_step_wp,
            env.step_count_wp,
            out,
        ],
        device=env.device,
    )


@wp.kernel
def _place_on_plate_kernel(
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    object_vel_a: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_vel_b: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_vel_c: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    joint_pos: wp.array(dtype=wp.float32, ndim=2),
    finger_ids: wp.array(dtype=wp.int32),
    target_slot: wp.array(dtype=wp.int32),
    reference_slot: wp.array(dtype=wp.int32),
    closed_q: float,
    open_q: float,
    inside_radius: float,
    plate_top: float,
    object_half_height: float,
    height_margin: float,
    upright_threshold: float,
    gripper_open_ratio: float,
    max_speed: float,
    hold_steps: int,
    hold_counter: wp.array(dtype=wp.int32),
    first_success_step: wp.array(dtype=wp.int32),
    step_count: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.bool),
):
    """Evaluates the place-absolute predicate and advances the hold latch.

    The device twin of :func:`tasks.cube_plate.success.place_on_plate_success`, condition for condition: the object's
    centre inside the plate's footprint, its bottom on the plate's top surface, upright, released and at rest.
    """
    i = wp.tid()
    step_count[i] = step_count[i] + 1

    target = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, target_slot[i])
    plate = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, reference_slot[i])
    t_pos = wp.transform_get_translation(target)
    t_quat = wp.transform_get_rotation(target)
    r_pos = wp.transform_get_translation(plate)

    dx = t_pos[0] - r_pos[0]
    dy = t_pos[1] - r_pos[1]
    inside = wp.sqrt(dx * dx + dy * dy) <= inside_radius

    bottom_error = wp.abs((t_pos[2] - object_half_height) - (r_pos[2] + plate_top))
    on_plate = bottom_error <= height_margin

    upright = st.upright_score(t_quat) > upright_threshold

    span = open_q - closed_q
    ratio = float(0.0)
    for k in range(finger_ids.shape[0]):
        r = (joint_pos[i, finger_ids[k]] - closed_q) / span
        ratio += wp.min(wp.max(r, 0.0), 1.0)
    ratio = ratio / float(finger_ids.shape[0])
    released = ratio >= gripper_open_ratio

    target_vel = st.select_object_velocity(object_vel_a, object_vel_b, object_vel_c, i, target_slot[i])
    stable = st.spatial_linear_speed(target_vel) <= max_speed

    predicate = inside and on_plate and upright and released and stable

    if first_success_step[i] < 0:
        if predicate:
            hold_counter[i] = hold_counter[i] + 1
            if hold_counter[i] >= hold_steps:
                first_success_step[i] = step_count[i]
        else:
            hold_counter[i] = 0

    out[i] = first_success_step[i] >= 0


def place_on_plate(
    env,
    out,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    closed_q: float = 0.0,
    open_q: float = 0.04,
    inside_radius: float = 0.033,
    plate_top: float = 0.004,
    object_half_height: float = 0.030,
    height_margin: float = 0.004,
    upright_threshold: float = 0.95,
    gripper_open_ratio: float = 0.90,
    max_speed: float = 0.05,
    hold_steps: int = 30,
) -> None:
    """Latching success termination, mirroring :func:`tasks.cube_plate.success.place_on_plate_success`.

    Args:
        env: Environment.
        out: Termination buffer, shape ``(num_envs,)``, dtype ``bool``.
        robot_cfg: Robot asset.
        closed_q: Gripper joint value when fully closed.
        open_q: Gripper joint value when fully open.
        inside_radius: How far the object's centre may be from the plate's axis [m].
        plate_top: Height of the plate's top surface above the plate's own origin [m].
        object_half_height: How far the object's bottom is below its origin [m].
        height_margin: Maximum ``|object bottom - plate top|`` [m]; must be smaller than the plate's thickness.
        upright_threshold: Minimum upright score [-].
        gripper_open_ratio: Minimum gripper opening ratio at success [-].
        max_speed: Maximum object speed to count as settled [m/s].
        hold_steps: Consecutive steps the predicate must hold to latch [-].
    """
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_place_on_plate_kernel,
        dim=env.num_envs,
        inputs=[
            *env.object_pose_warps(),
            *env.object_vel_warps(),
            gripper_position_warp(env),
            env.finger_joint_ids_wp,
            env.target_slot_wp,
            env.reference_slot_wp,
            float(closed_q),
            float(open_q),
            float(inside_radius),
            float(plate_top),
            float(object_half_height),
            float(height_margin),
            float(upright_threshold),
            float(gripper_open_ratio),
            float(max_speed),
            int(hold_steps),
            env.success_hold_wp,
            env.first_success_step_wp,
            env.step_count_wp,
            out,
        ],
        device=env.device,
    )


def object_dropped(env, out, min_height: float = -0.05, workspace_half_extent: float = 1.0) -> None:
    """Terminates an episode whose target object left the table or the workspace.

    Both checks are in the **environment-local frame** (the object's pose minus ``env_origins``): environments are spread
    over a grid, so a world-space bound would fire immediately in every environment but the first.

    Args:
        env: Environment.
        out: Termination buffer, shape ``(num_envs,)``, dtype ``bool``.
        min_height: Height below the environment origin at which the object counts as dropped [m].
        workspace_half_extent: Half-extent of the allowed ``xy`` region about the environment origin [m].
    """
    wp.launch(
        kernel=_object_dropped_kernel,
        dim=env.num_envs,
        inputs=[
            *env.object_pose_warps(),
            env.target_slot_wp,
            env.env_origins_wp,
            float(min_height),
            float(workspace_half_extent),
            out,
        ],
        device=env.device,
    )

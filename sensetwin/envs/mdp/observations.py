"""Observation terms for manipulation tasks.

Every term follows the upstream warp contract: ``func(env, out, **params) -> None`` writing into a pre-allocated
``out`` buffer of shape ``(num_envs, out_dim)``, dtype ``float32``, declared with
``@generic_io_descriptor_warp(out_dim=...)`` so the environment can check the declared dimension.

The environment-owned arrays these terms read are documented in :mod:`tasks.mdp.state`. Object poses are read live from
the scene's objects through ``env.object_pose_warps()`` and selected by slot inside the kernel.
"""

from __future__ import annotations

import warp as wp

from sensetwin.sim.backends import SceneEntityCfg, generic_io_descriptor_warp
import sensetwin.envs.mdp.state as st
from sensetwin.envs.mdp.robotiq import gripper_position_warp

__all__ = [
    "object_lin_vel",
    "object_pos_in_base",
    "object_quat_in_base",
    "goal_pos_in_base",
    "gripper_contact_forces",
    "gripper_joint_pos",
    "gripper_open_ratio",
    "reference_pos_in_base",
    "side_command",
]


@wp.kernel
def _gather_columns_kernel(
    src: wp.array(dtype=wp.float32, ndim=2),
    ids: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Gathers selected columns of a 2D buffer into a dense output."""
    env_id, k = wp.tid()
    out[env_id, k] = src[env_id, ids[k]]


@wp.kernel
def _object_pos_in_base_kernel(
    base_pose_w: wp.array(dtype=wp.transformf),
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the selected object's position in the base frame."""
    i = wp.tid()
    target = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i])
    p = st.relative_vec_in_base(base_pose_w[i], wp.transform_get_translation(target))
    out[i, 0] = p[0]
    out[i, 1] = p[1]
    out[i, 2] = p[2]


@wp.kernel
def _object_quat_in_base_kernel(
    base_pose_w: wp.array(dtype=wp.transformf),
    object_pose_a: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_b: wp.array(dtype=wp.transformf, ndim=2),
    object_pose_c: wp.array(dtype=wp.transformf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the selected object's orientation in the base frame, as ``(x, y, z, w)``."""
    i = wp.tid()
    target = st.select_object_pose(object_pose_a, object_pose_b, object_pose_c, i, slot[i])
    q = st.relative_quat_in_base(base_pose_w[i], wp.transform_get_rotation(target))
    out[i, 0] = q[0]
    out[i, 1] = q[1]
    out[i, 2] = q[2]
    out[i, 3] = q[3]


@wp.kernel
def _goal_pos_in_base_kernel(
    base_pose_w: wp.array(dtype=wp.transformf),
    reference_reset_pos_w: wp.array(dtype=wp.float32, ndim=2),
    side_sign: wp.array(dtype=wp.float32),
    goal_gap: float,
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the goal point (relative to the reference object) in the base frame."""
    i = wp.tid()
    ref = reference_reset_pos_w[i]
    goal_w = wp.vec3f(ref[0], ref[1] + side_sign[i] * goal_gap, ref[2])
    p = st.relative_vec_in_base(base_pose_w[i], goal_w)
    out[i, 0] = p[0]
    out[i, 1] = p[1]
    out[i, 2] = p[2]


@wp.kernel
def _object_lin_vel_kernel(
    object_vel_a: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_vel_b: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_vel_c: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    slot: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the selected object's linear velocity in the world frame."""
    i = wp.tid()
    v = wp.spatial_top(st.select_object_velocity(object_vel_a, object_vel_b, object_vel_c, i, slot[i]))
    out[i, 0] = v[0]
    out[i, 1] = v[1]
    out[i, 2] = v[2]


@wp.kernel
def _side_command_kernel(
    side_sign: wp.array(dtype=wp.float32),
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the requested placement side as a scalar command."""
    i = wp.tid()
    out[i, 0] = side_sign[i]


@wp.kernel
def _gripper_open_ratio_kernel(
    joint_pos: wp.array(dtype=wp.float32, ndim=2),
    finger_ids: wp.array(dtype=wp.int32),
    closed_q: float,
    open_q: float,
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the mean gripper opening ratio in ``[0, 1]``."""
    i = wp.tid()
    span = open_q - closed_q
    ratio = float(0.0)
    for k in range(finger_ids.shape[0]):
        q = joint_pos[i, finger_ids[k]]
        r = (q - closed_q) / span
        ratio += wp.min(wp.max(r, 0.0), 1.0)
    out[i, 0] = ratio / float(finger_ids.shape[0])


@generic_io_descriptor_warp(out_dim=2, observation_type="GripperState")
def gripper_joint_pos(env, out, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Gripper finger joint positions [m or rad, depending on joint type], shape ``(num_envs, 2)``.

    Requires the environment to expose ``finger_joint_ids_wp``.
    """
    asset = env.scene[robot_cfg.name]
    ids = env.finger_joint_ids_wp
    wp.launch(
        kernel=_gather_columns_kernel,
        dim=(env.num_envs, ids.shape[0]),
        inputs=[gripper_position_warp(env), ids, out],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=1, observation_type="GripperState")
def gripper_open_ratio(
    env, out, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), closed_q: float = 0.0, open_q: float = 0.04
) -> None:
    """Gripper opening ratio in ``[0, 1]``, where ``1`` is fully open [-], shape ``(num_envs, 1)``.

    The ratio is computed against the task's commanded endpoints rather than joint limits, so no lazily-built
    joint-limit buffer is touched inside the captured step loop.
    """
    asset = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_gripper_open_ratio_kernel,
        dim=env.num_envs,
        inputs=[gripper_position_warp(env), env.finger_joint_ids_wp, float(closed_q), float(open_q), out],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=3, observation_type="ObjectState")
def object_pos_in_base(env, out, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Position of the *target* object in the robot base frame [m], shape ``(num_envs, 3)``."""
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_object_pos_in_base_kernel,
        dim=env.num_envs,
        inputs=[robot.data.root_link_pose_w.warp, *env.object_pose_warps(), env.target_slot_wp, out],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=4, observation_type="ObjectState")
def object_quat_in_base(env, out, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Orientation of the *target* object in the robot base frame as ``(x, y, z, w)`` [-], shape ``(num_envs, 4)``."""
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_object_quat_in_base_kernel,
        dim=env.num_envs,
        inputs=[robot.data.root_link_pose_w.warp, *env.object_pose_warps(), env.target_slot_wp, out],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=3, observation_type="ObjectState")
def reference_pos_in_base(env, out, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    """Position of the *reference* object in the robot base frame [m], shape ``(num_envs, 3)``."""
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_object_pos_in_base_kernel,
        dim=env.num_envs,
        inputs=[robot.data.root_link_pose_w.warp, *env.object_pose_warps(), env.reference_slot_wp, out],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=3, observation_type="ObjectState")
def goal_pos_in_base(
    env,
    out,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goal_gap: float = 0.10,
) -> None:
    """The goal point the target object is driven to, in the robot base frame [m], shape ``(num_envs, 3)``.

    Args:
        env: Environment.
        out: Output buffer.
        robot_cfg: Robot asset.
        goal_gap: Lateral distance from the reference object to the goal point [m].
    """
    robot = env.scene[robot_cfg.name]
    wp.launch(
        kernel=_goal_pos_in_base_kernel,
        dim=env.num_envs,
        inputs=[
            robot.data.root_link_pose_w.warp,
            env.reference_reset_pos_wp,
            env.side_sign_wp,
            float(goal_gap),
            out,
        ],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=1, observation_type="TaskCommand")
def side_command(env, out) -> None:
    """Requested placement side as ``+1`` (``+y``) or ``-1`` (``-y``) [-], shape ``(num_envs, 1)``."""
    wp.launch(kernel=_side_command_kernel, dim=env.num_envs, inputs=[env.side_sign_wp, out], device=env.device)


@wp.kernel
def _gripper_contact_forces_kernel(
    forces: wp.array(dtype=wp.vec3f, ndim=2),
    indices: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.float32, ndim=2),
):
    """Writes the *magnitude* of each jaw's net contact force."""
    env_id, finger = wp.tid()
    f = forces[env_id, indices[finger]]
    out[env_id, finger] = wp.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2])


@generic_io_descriptor_warp(out_dim=2, observation_type="GripperState")
def gripper_contact_forces(env, out) -> None:
    """Magnitude of each jaw's net contact force [N], shape ``(num_envs, 2)``. Privileged.

    The magnitude rather than the vector: the grip check asks *whether* a jaw is loaded, and the force direction on a
    jaw is fixed by the geometry — it points across the jaw's closing axis. Keeping the vector would triple the
    dimension to carry two components of pure sign.

    Requires the environment to expose ``contact_force_warps()``.
    """
    from sensetwin.envs.mdp.force import jaw_indices_warp
    wp.launch(
        kernel=_gripper_contact_forces_kernel,
        dim=(env.num_envs, 2),
        inputs=[env.contact_force_warps(), jaw_indices_warp(env), out],
        device=env.device,
    )


@generic_io_descriptor_warp(out_dim=3, observation_type="ObjectState")
def object_lin_vel(env, out) -> None:
    """Linear velocity of the target object in the world frame [m/s], shape ``(num_envs, 3)``. Privileged."""
    wp.launch(
        kernel=_object_lin_vel_kernel,
        dim=env.num_envs,
        inputs=[*env.object_vel_warps(), env.target_slot_wp, out],
        device=env.device,
    )

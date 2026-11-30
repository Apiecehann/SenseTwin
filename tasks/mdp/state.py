"""Shared device functions and the environment-owned array contract for the warp MDP terms.

**Environment-owned arrays.** Terms in this package read per-environment task state that the task env allocates before
the first reset. The contract is:

==================================  =========================  ==========================================
Attribute                           Type/shape                  Meaning
==================================  =========================  ==========================================
``object_names``                       ``tuple[str, ...]``         scene asset names, in slot order
``object_pose_warps()``                ``3 x transformf (N,1)``    world pose of each object asset (live sim binding)
``object_vel_warps()``                 ``3 x spatial (N,1)``       world COM velocity of each object asset (live sim binding)
``target_slot_wp``                  ``int32 (num_envs,)``       slot of the object to move
``reference_slot_wp``               ``int32 (num_envs,)``       slot of the object it moves relative to
``side_sign_wp``                    ``float32 (num_envs,)``      ``+1`` place on ``+y``, ``-1`` on ``-y``
``reference_reset_pos_wp``          ``float32 (num_envs, 3)``   goal captured at reset (goal frame)
``success_hold_wp``                 ``int32 (num_envs,)``       consecutive steps the predicate has held
``first_success_step_wp``           ``int32 (num_envs,)``       step at which success latched, else ``-1``
``step_count_wp``                   ``int32 (num_envs,)``       steps since the last reset
``finger_joint_ids_wp``             ``int32 (num_fingers,)``    gripper joint indices within the robot
``env_origins_wp``                  ``vec3f (num_envs,)``       env origin in the world (upstream-provided)
``ee_body_id``                      ``int``                     end-effector body index within the robot
==================================  =========================  ==========================================

Unlike the rest of the contract, the object poses are **not** copied into task-owned buffers: each object is its own
``RigidObject`` asset, so their pose and velocity arrays are the simulation's own bindings and are read live
through :func:`select_object_pose` / :func:`select_object_velocity`. Nothing is gathered per step, and the terms read
exactly one object per environment instead of all of them.

**There are always three slots, and a task with fewer objects repeats one.** A warp kernel's signature is compiled from
the arrays it is given, so ``select_object_pose`` takes three of them and a task cannot pass two; the cup family's three
cups fill them, and a two-object task (a cube and a plate) names its third slot and never selects it. A slot nothing
selects costs one array reference and nothing at step time, and the alternative — a kernel per object count — would be a
second implementation of every term for every scene.

*Why one asset per object and not one collection*: see ``docs/02-tasks`` §7c. Upstream's Newton
``RigidObjectCollectionData`` binds object states through ``ArticulationView.get_root_velocities``, which returns
``None`` for any view that is not floating-base — and a plain rigid body is not — so constructing a collection of
objects aborts. The single-object class handles the same case correctly, so a task uses one of those per object.

All task-owned buffers are pre-allocated (no allocation inside the step loop) and are never re-bound, so their
pointers stay stable across CUDA-graph capture and replay.

**Capture safety.** Only Tier-1 asset accessors are used — ``joint_pos``, ``joint_vel``, ``root_link_pose_w``,
``body_link_pose_w``, ``body_com_vel_w``, ``root_com_vel_w``. The ``@capture_unsafe`` lazy accessors
(``root_com_pose_w``, ``root_link_vel_w``, ``body_link_vel_w``, ``projected_gravity_b``) raise at runtime while
capturing, so they must never appear in a term.
"""

from __future__ import annotations

from typing import Any

import warp as wp

__all__ = [
    "OBJECT_SLOTS",
    "relative_quat_in_base",
    "relative_vec_in_base",
    "select_object_pose",
    "select_object_velocity",
    "spatial_linear_speed",
    "to_int32_warp",
    "upright_score",
]

OBJECT_SLOTS: int = 3
"""Number of object slots a task environment exposes (``0``, ``1``, ``2``)."""


def to_int32_warp(indices: Any, device: str | None = None) -> wp.array:
    """Converts resolved joint/body indices into an ``int32`` device array.

    The index type upstream hands back depends on the workflow: the warp-first manager path returns plain Python
    lists, the stable path returns torch tensors, and callers may already hold a warp array. All three are accepted so
    a term does not have to know which path it is running on. This runs once at construction, never in the step loop.

    Args:
        indices: List, tuple, numpy array, torch tensor, or warp array of integer indices.
        device: Device for the new array; ignored when *indices* is already a warp array.

    Returns:
        An ``int32`` array on the requested device.

    Raises:
        TypeError: If the input cannot be interpreted as a sequence of indices.
    """
    if isinstance(indices, wp.array):
        if indices.dtype == wp.int32:
            return indices
        return wp.array(indices, dtype=wp.int32, device=indices.device)
    if hasattr(indices, "to") and hasattr(indices, "contiguous"):  # torch tensor
        return wp.from_torch(indices.to(dtype=__import__("torch").int32).contiguous(), dtype=wp.int32)
    try:
        import numpy as np

        host = np.asarray(indices, dtype=np.int32)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"cannot interpret {type(indices).__name__} as joint/body indices: {indices!r}") from exc
    return wp.array(host, dtype=wp.int32, device=device)


@wp.func
def select_object_pose(
    object_a: wp.array(dtype=wp.transformf, ndim=2),
    object_b: wp.array(dtype=wp.transformf, ndim=2),
    object_c: wp.array(dtype=wp.transformf, ndim=2),
    env_id: int,
    slot: int,
) -> wp.transformf:
    """Returns the world pose of the object in *slot* for one environment.

    Args:
        object_a: Pose array of slot 0, shape ``(num_envs, 1)``.
        object_b: Pose array of slot 1, shape ``(num_envs, 1)``.
        object_c: Pose array of slot 2, shape ``(num_envs, 1)``.
        env_id: Environment index.
        slot: Slot index; anything other than ``0`` or ``1`` resolves to slot ``2``.

    Returns:
        The object's pose in the world frame.
    """
    if slot == 0:
        return object_a[env_id, 0]
    if slot == 1:
        return object_b[env_id, 0]
    return object_c[env_id, 0]


@wp.func
def select_object_velocity(
    object_a: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_b: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    object_c: wp.array(dtype=wp.spatial_vectorf, ndim=2),
    env_id: int,
    slot: int,
) -> wp.spatial_vectorf:
    """Returns the world COM velocity of the object in *slot* for one environment.

    Args:
        object_a: Velocity array of slot 0, shape ``(num_envs, 1)``.
        object_b: Velocity array of slot 1, shape ``(num_envs, 1)``.
        object_c: Velocity array of slot 2, shape ``(num_envs, 1)``.
        env_id: Environment index.
        slot: Slot index; anything other than ``0`` or ``1`` resolves to slot ``2``.

    Returns:
        The object's spatial velocity (linear components first) in the world frame.
    """
    if slot == 0:
        return object_a[env_id, 0]
    if slot == 1:
        return object_b[env_id, 0]
    return object_c[env_id, 0]


@wp.func
def upright_score(quat: wp.quatf) -> float:
    """Returns ``dot(R(q) @ +z, +z)`` in ``[-1, 1]`` [-].

    Args:
        quat: Orientation ``(x, y, z, w)``.

    Returns:
        The upright score; ``1.0`` is perfectly upright.
    """
    return wp.quat_rotate(quat, wp.vec3f(0.0, 0.0, 1.0))[2]


@wp.func
def spatial_linear_speed(vel: wp.spatial_vectorf) -> float:
    """Returns the linear speed of a spatial velocity [m/s].

    Args:
        vel: Spatial velocity, linear components first.

    Returns:
        ``|linear velocity|`` [m/s].
    """
    v = wp.spatial_top(vel)
    return wp.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


@wp.func
def relative_vec_in_base(base_pose: wp.transformf, point_w: wp.vec3f) -> wp.vec3f:
    """Returns *point_w* expressed in the frame of *base_pose*.

    Args:
        base_pose: Reference frame pose in the world.
        point_w: Point in the world frame.

    Returns:
        The point in the reference frame [m].
    """
    return wp.quat_rotate_inv(wp.transform_get_rotation(base_pose), point_w - wp.transform_get_translation(base_pose))


@wp.func
def relative_quat_in_base(base_pose: wp.transformf, quat_w: wp.quatf) -> wp.quatf:
    """Returns *quat_w* expressed in the frame of *base_pose*.

    Args:
        base_pose: Reference frame pose in the world.
        quat_w: Orientation in the world frame.

    Returns:
        The orientation in the reference frame.
    """
    return wp.quat_inverse(wp.transform_get_rotation(base_pose)) * quat_w

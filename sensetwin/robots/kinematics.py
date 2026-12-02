"""Numerical kinematics: a *tool point* and damped-least-squares inverse kinematics.

This is deliberately not a planner. It is the smallest thing that lets a scripted controller move the gripper to a
position: a controlled point on the robot, the geometric Jacobian the articulation already provides, and one
damped-least-squares step per control tick. There is no collision avoidance, no joint-limit handling and no trajectory
optimisation — cuRobo (or an equivalent) remains Module 04's real deliverable.

Why a *tool point*: the body whose Jacobian we want is not the body we want to control. ``panda_hand`` is the hand
base, while the grasp happens between the two fingers. The controlled point is therefore the midpoint of the two
finger link origins, and because a midpoint is a linear function of its two points, its Jacobian is the mean of theirs.

Why *orientation* as well as position: a position-only task leaves the wrist free, so the hand arrives tilted and the
finger pads — which hang below the link origins the point is built from — land somewhere other than the point that was
controlled. :func:`solve_position_step` therefore stacks an optional angular task under the linear one, using the
world-frame angular rows of the same Jacobian and the matrix-based error of :func:`orientation_error`.

Torch only — no ``warp`` import. The articulation's proxy accessors expose ``.torch`` views, so this module stays
inside the dependency rule without a carve-out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from sensetwin.sim.backends.torch_runtime import solve_linear_system

__all__ = [
    "ToolPoint",
    "angular_velocity",
    "axis_alignment_error",
    "finger_tool_point",
    "orientation_error",
    "quat_to_matrix",
    "resolve_jacobian_rows",
    "rotation_vector",
    "servo_lead_factor",
    "solve_position_step",
]


@dataclass(frozen=True, slots=True)
class ToolPoint:
    """A controlled point on the robot, as the mean of one or more body link origins.

    Attributes:
        name: Human label, for messages.
        body_ids: Body indices whose link origins are averaged to make the point.
        jacobian_rows: Matching rows of :attr:`body_link_jacobian_w` (``body_id - num_base_dofs`` for a fixed base).
    """

    name: str
    body_ids: tuple[int, ...]
    jacobian_rows: tuple[int, ...]
    local_offset: tuple[float, float, float] = (0.,0.,0.)

    def position(self, body_link_pose: torch.Tensor) -> torch.Tensor:
        """Returns the tool point's world position.

        Args:
            body_link_pose: ``(num_envs, num_bodies, 7)`` link poses in the world.

        Returns:
            ``(num_envs, 3)`` world position of the tool point [m].
        """
        points=body_link_pose[:,list(self.body_ids),:3]
        if any(self.local_offset):
            q=body_link_pose[:,list(self.body_ids),3:].reshape(-1,4)
            offset=torch.tensor(self.local_offset,device=q.device,dtype=q.dtype)
            shift=(quat_to_matrix(q)@offset).reshape(points.shape)
            points=points+shift
        return points.mean(dim=1)

    def linear_jacobian(self, body_link_jacobian: torch.Tensor, joint_ids: Sequence[int], body_link_pose: torch.Tensor | None = None) -> torch.Tensor:
        """Returns the tool point's linear Jacobian with respect to the selected joints.

        Args:
            body_link_jacobian: ``(num_envs, num_jacobi_bodies, 6, num_dofs)`` world-frame link Jacobians.
            joint_ids: Joint columns to keep, in the order the joint targets are expressed in.

        Returns:
            ``(num_envs, 3, len(joint_ids))`` linear Jacobian of the tool point.
        """
        columns = list(joint_ids)
        rows = body_link_jacobian[:, list(self.jacobian_rows)][..., 0:3, :][..., columns]
        if any(self.local_offset):
            if body_link_pose is None:
                raise ValueError("an offset tool Jacobian needs current body poses")
            q=body_link_pose[:,list(self.body_ids),3:].reshape(-1,4)
            offset=torch.tensor(self.local_offset,device=q.device,dtype=q.dtype)
            shift=(quat_to_matrix(q)@offset).reshape(body_link_pose.shape[0],len(self.body_ids),3)
            angular=body_link_jacobian[:,list(self.jacobian_rows)][...,3:6,:][...,columns]
            rows=rows+torch.cross(angular.transpose(-1,-2),shift.unsqueeze(-2).expand_as(angular.transpose(-1,-2)),dim=-1).transpose(-1,-2)
        return rows.mean(dim=1)

    def angular_jacobian(self, body_link_jacobian: torch.Tensor, joint_ids: Sequence[int]) -> torch.Tensor:
        """Returns the tool point's angular Jacobian with respect to the selected joints.

        Rows ``3:6`` of ``body_link_jacobian_w``, which upstream documents as "per-body geometric Jacobian referenced
        at each body's link origin **in world frame**" — so ``ω_world = J_angular · q̇``, checked at runtime: driving
        one joint at a time through the action path, the world-frame prediction matches the measured rotation-vector
        change of ``panda_hand`` to `cos = +1.0000` for all seven joints, while the body-frame reading gives as low as
        `−0.54`.

        Averaging over the tool point's bodies is exact rather than approximate here: the fingers are prismatic
        children of the hand, so they share its angular Jacobian.

        Args:
            body_link_jacobian: ``(num_envs, num_jacobi_bodies, 6, num_dofs)`` world-frame link Jacobians.
            joint_ids: Joint columns to keep, in the order the joint targets are expressed in.

        Returns:
            ``(num_envs, 3, len(joint_ids))`` angular Jacobian of the tool point [rad/m].
        """
        columns = list(joint_ids)
        rows = body_link_jacobian[:, list(self.jacobian_rows)][..., 3:6, :][..., columns]
        return rows.mean(dim=1)


def resolve_jacobian_rows(body_ids: Sequence[int], num_base_dofs: int) -> tuple[int, ...]:
    """Maps body indices to :attr:`body_link_jacobian_w` rows.

    Upstream's contract (``base_articulation_data.py``): ``jacobi_body_idx == body_idx - 1`` for a fixed base, because
    the fixed root body has no Jacobian row; ``jacobi_body_idx == body_idx`` for a floating base, where the root *is*
    a Jacobian body. The offset therefore depends on whether the root is fixed, **not** on ``num_base_dofs`` — a
    fixed-base arm has ``num_base_dofs == 0`` and still needs the offset of one.

    Getting this wrong is an off-by-one that reads one row past the end of the Jacobian, which on CUDA is a
    device-side assert rather than a Python exception.

    Args:
        body_ids: Body indices from ``find_bodies``.
        num_base_dofs: Floating-base degrees of freedom; ``0`` for a fixed-base arm.

    Returns:
        The matching Jacobian row indices.
    """
    offset = 0 if num_base_dofs else 1
    return tuple(int(body_id) - offset for body_id in body_ids)


def finger_tool_point(
    robot: Any,
    finger_bodies: Sequence[str] = ("panda_leftfinger", "panda_rightfinger"),
) -> ToolPoint:
    """Builds the midpoint-of-the-fingers tool point for an articulation.

    Args:
        robot: The articulation asset.
        finger_bodies: Body names to average.

    Returns:
        The tool point.

    Raises:
        RuntimeError: If the named bodies do not resolve.
    """
    body_ids, body_names = robot.find_bodies(list(finger_bodies), preserve_order=True)
    if len(body_names) != len(finger_bodies):
        raise RuntimeError(f"expected bodies {list(finger_bodies)}, found {body_names}")
    num_base_dofs = int(getattr(robot, "num_base_dofs", 0) or 0)
    return ToolPoint(
        name="finger_midpoint",
        body_ids=tuple(int(i) for i in body_ids),
        jacobian_rows=resolve_jacobian_rows(body_ids, num_base_dofs),
    )


def servo_lead_factor(
    stiffness: torch.Tensor,
    damping: torch.Tensor,
    control_dt: float,
    *,
    min_lead: float = 1.0,
    max_lead: float = 20.0,
) -> torch.Tensor:
    """Returns the per-joint command lead that cancels a first-order joint-servo lag [-].

    A joint driven by ``effort = kp (q_target - q) - kd q̇`` tracks a *ramp* target with the first-order time constant
    ``τ = kd / kp``: holding a constant target offset ``e`` drives the joint at ``q̇ = (kp / kd)·e``. A resolved-rate
    command of ``dq`` per control step, issued as ``q_target = q + dq``, therefore advances the joint by only
    ``(dt / τ)·dq`` per step. Measured on this stack at 400/80 and 30 Hz: 15-16 % of the commanded delta per step,
    which is exactly ``dt / τ = (1/30)/(80/400) = 1/6``. Multiplying the commanded delta by ``τ / dt`` makes the servo
    realise the whole delta within one control step — the difference between a scripted reference the arm can follow
    and one that outruns it 7:1.

    This is a *plant* property, not a kinematic one: it is read from the gains the simulation actually holds, so it
    follows the config rather than a hard-coded number.

    Args:
        stiffness: ``(num_envs, num_joints)`` joint stiffness [N·m/rad].
        damping: ``(num_envs, num_joints)`` joint damping [N·m·s/rad].
        control_dt: Control timestep [s].
        min_lead: Lower clamp on the lead [-]; ``1`` leaves the command untouched.
        max_lead: Upper clamp on the lead [-], so a near-zero stiffness cannot demand an absurd lead.

    Returns:
        ``(num_envs, num_joints)`` lead factors [-]. Joints with ``stiffness <= 0`` (an explicit-torque actuator,
        where the lag model does not apply) get ``min_lead``.
    """
    tau_over_dt = damping / control_dt
    positive = stiffness > 0.0
    lead = torch.where(positive, tau_over_dt / stiffness.clamp(min=1e-9), torch.ones_like(stiffness))
    return lead.clamp(min=min_lead, max=max_lead)


def quat_to_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Converts ``(x, y, z, w)`` unit quaternions to rotation matrices.

    Deliberately matrix-based. An orientation error can be built from quaternions directly, but then the double cover
    bites: ``q`` and ``-q`` are the same orientation, so a quaternion difference reports a 2π-sized error for a pose
    that is already correct. Matrices have no such ambiguity.

    Args:
        quat: ``(num_envs, 4)`` unit quaternions in ``(x, y, z, w)`` order.

    Returns:
        ``(num_envs, 3, 3)`` rotation matrices, ``R = [x_axis | y_axis | z_axis]`` in columns.
    """
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    row0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1)
    row1 = torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1)
    row2 = torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Returns the axis-angle vector of a rotation matrix [rad].

    The inverse of Rodrigues, and the log map rather than the small-angle shortcut ``vee(R − Rᵀ)/2``. That shortcut is
    exact to first order and 2% low at 20°, which is exactly the regime a diagnostic at a 30 Hz control rate lives in: a
    grasped object can gain **23° of tilt in one step**, and the question being asked of this number is usually *which of
    two candidate causes is bigger*, where 2% is the least of the error terms — the linearised form also reports an axis
    that drifts as the angle grows.

    Args:
        rotation: ``(3, 3)`` rotation matrix.

    Returns:
        ``(3,)`` rotation vector: its direction is the axis and its length the angle [rad]. Zero for the identity.
    """
    cosine = max(-1.0, min(1.0, 0.5 * (float(np.trace(rotation)) - 1.0)))
    angle = math.acos(cosine)
    skew = np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ]
    )
    if angle < 1e-8:
        return 0.5 * skew
    return skew * (angle / (2.0 * math.sin(angle)))


def angular_velocity(previous: np.ndarray, current: np.ndarray, dt: float) -> np.ndarray:
    """Returns the world-frame angular velocity between two orientations [rad/s].

    A finite difference of *pose*, deliberately, and not a velocity read from the simulator: on this project's Newton
    path ``RigidObjectData.body_link_vel_w`` reads **exactly zero** for a rigid object while its pose turns through
    several degrees per step — the velocity proxies are not populated here, so reading them answers "no rotation" for an
    object that is tumbling at 4 rad/s. Differencing the poses is the same quantity the solver integrated and needs
    nothing subscribed.

    Args:
        previous: ``(3, 3)`` rotation at the previous sample.
        current: ``(3, 3)`` rotation now.
        dt: Interval between the two samples [s].

    Returns:
        ``(3,)`` angular velocity in the world frame [rad/s].

    Raises:
        ValueError: If ``dt`` is not positive, which would silently turn a rate into a sign flip.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    return rotation_vector(current @ previous.T) / dt


def orientation_error(current: torch.Tensor, desired: torch.Tensor) -> torch.Tensor:
    """Returns the world-frame rotation vector that takes ``current`` to ``desired``.

    ``e = ½ Σᵢ (aᵢ × aᵢᵈ)`` over the three axes of each rotation matrix. For ``R_desired = exp(δ) R_current`` with a
    small ``δ``, each term contributes ``eᵢ × (δ × eᵢ) = δ − eᵢ(eᵢ·δ)`` and the sum over an orthonormal basis is
    ``2δ``, so the half recovers ``δ`` exactly to first order.

    That sum is ``2 sin(θ)·u`` for a *finite* rotation, so the magnitude is rescaled by ``atan2`` against the
    relative rotation's trace (``cos θ = (Σ aᵢ·aᵢᵈ − 1)/2``) to return ``θ·u`` rather than ``sin(θ)·u``. The
    difference matters: ``sin`` peaks at 90° and *vanishes* at 180°, so an unscaled error silently loses all authority
    exactly when the pose is furthest from the target — which is the failure this section of the code has already been
    through once.

    Args:
        current: ``(num_envs, 3, 3)`` current rotation matrices.
        desired: ``(num_envs, 3, 3)`` desired rotation matrices.

    Returns:
        ``(num_envs, 3)`` rotation vectors in the world frame [rad]. Undefined at exactly 180°, where the shortest
        arc's axis is ambiguous and this returns zero — use :func:`axis_alignment_error` when the rotation can be that
        large.
    """
    current_axes = current.transpose(1, 2)  # (n, 3, 3): rows are the axes
    desired_axes = desired.transpose(1, 2)
    cross = torch.cross(current_axes, desired_axes, dim=-1)
    summed = cross.sum(dim=1)  # = 2 sin(theta) * axis
    norm = torch.linalg.norm(summed, dim=-1, keepdim=True)
    sin_theta = 0.5 * norm
    cos_theta = 0.5 * ((current_axes * desired_axes).sum(dim=(1, 2), keepdim=False) - 1.0).unsqueeze(-1)
    angle = torch.atan2(sin_theta, cos_theta.clamp(-1.0, 1.0))
    return summed / norm.clamp(min=1e-9) * angle


def axis_alignment_error(current: torch.Tensor, world_axis: torch.Tensor, axis: int = 2) -> torch.Tensor:
    """Returns the shortest-arc rotation vector that brings a body axis onto a world axis [rad].

    The 2-degree-of-freedom specialisation of :func:`orientation_error`, and the one a parallel-jaw grasp needs: it
    constrains the *tilt* of the chosen body axis and deliberately leaves the rotation **about** it free.

    Leaving that spin free is not a simplification, it is a requirement. The jaws are symmetric, so a hand yawed 180°
    about the approach axis grasps exactly as well as one yawed 0° — but a task that pins the full orientation reports
    that pose as a ~180° error, which :func:`orientation_error` cannot represent at all (the shortest arc's axis is
    ambiguous there), so the controller has nothing to correct. Measured: pinning the full hand orientation left the
    tool 380-1000 mrad off, with the wrist driven against a joint limit, while the position-only baseline was 296 mrad
    and the *full* error read 43.8 mrad at the same pose. That combination — a 296 mrad tilt with a 43.8 mrad error —
    is only possible if the error is dominated by the free spin, which is exactly what the tilt-only form removes.
    With this form the tilt reaches 0.0 mrad, where the full-orientation task managed 380-1000 mrad.

    Args:
        current: ``(num_envs, 3, 3)`` rotation matrices; column ``axis`` is the body axis to align.
        world_axis: ``(3,)`` unit world direction to align that axis with.
        axis: Which column of ``current`` is the controlled axis.

    Returns:
        ``(num_envs, 3)`` rotation vectors in the world frame [rad], perpendicular to the current axis.
    """
    body_axis = current[:, :, axis]
    target = world_axis.reshape(1, 3).to(body_axis.dtype).expand_as(body_axis)
    cross = torch.cross(body_axis, target, dim=-1)
    norm = torch.linalg.norm(cross, dim=-1, keepdim=True)
    angle = torch.acos((body_axis * target).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0))
    # The shortest arc is degenerate both when the axes already agree (angle 0, so the axis does not matter) and when
    # they are antiparallel (angle pi, where any perpendicular will do). Pick a deterministic perpendicular for the
    # second case rather than propagating a 0/0.
    helper = torch.zeros_like(body_axis)
    helper[:, 2] = 1.0
    parallel_to_z = (helper * body_axis).sum(dim=-1, keepdim=True).abs() > 0.9
    helper = torch.where(parallel_to_z, torch.tensor([1.0, 0.0, 0.0], device=current.device, dtype=current.dtype).expand_as(body_axis), helper)
    fallback = torch.cross(body_axis, helper, dim=-1)
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    direction = torch.where(norm > 1e-6, cross / norm.clamp(min=1e-9), fallback)
    return direction * angle


def solve_position_step(
    current_position: torch.Tensor,
    jacobian: torch.Tensor,
    target_position: torch.Tensor,
    *,
    q_current: torch.Tensor | None = None,
    q_rest: torch.Tensor | None = None,
    posture_gain: float = 0.0,
    damping: float = 0.05,
    gain: float = 0.6,
    max_joint_step: float = 0.20,
    max_tool_step: float | None = None,
    clip_error: float = 0.25,
    orientation_error: torch.Tensor | None = None,
    angular_jacobian: torch.Tensor | None = None,
    orientation_weight: float = 1.0,
    clip_orientation_error: float = 0.5,
) -> torch.Tensor:
    """One damped-least-squares step towards a target position, optionally with a target orientation.

    ``dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e`` — the standard damped pseudo-inverse, which stays finite near singularities (the
    Franka's fully-extended reach is exactly where an undamped inverse would explode).

    A three-dimensional position task on a seven-joint arm leaves a four-dimensional null space, and an integrator
    that ignores it drifts: the arm reaches the target and then wanders, which is how a scripted descent ends up
    sweeping a fingertip through the object instead of lowering onto it. When ``q_rest`` is supplied, the null-space
    projection pulls the posture back towards it::

        dq = J⁺e + (I − J⁺J)·k·(q_rest − q)

    Supplying ``orientation_error`` **and** ``angular_jacobian`` stacks a second, angular task under the position one,
    making it a 6-row pose task::

        J = [ J_linear ; w · J_angular ]        e = [ e_position ; w · e_orientation ]

    The two halves are in different units — metres and radians — so ``orientation_weight`` is what trades one against
    the other; the damping is shared. A full pose task constrains six of the arm's seven degrees of freedom, leaving a
    one-dimensional null space instead of four, so it can make a target unreachable that a position-only task reached.
    Weighting the angular half *below* 1.0 softens it into a preference rather than a constraint.

    Args:
        current_position: ``(num_envs, 3)`` current tool position in the world [m].
        jacobian: ``(num_envs, 3, num_joints)`` linear Jacobian of the tool point.
        target_position: ``(num_envs, 3)`` desired tool position in the world [m].
        q_current: ``(num_envs, num_joints)`` current joint positions [rad]; required for the posture term.
        q_rest: ``(num_envs, num_joints)`` preferred joint positions [rad]; required for the posture term.
        posture_gain: Null-space pull towards ``q_rest`` per step [-]; ``0`` disables it.
        damping: Damping factor λ [-]; larger is slower but more stable.
        gain: Fraction of the computed step to apply [-].
        max_joint_step: Per-step clamp on each joint's displacement [rad]; keeps a bad Jacobian from commanding a
            wild jump.
        max_tool_step: Per-step clamp on the *tool* displacement [m]. Preferred over the joint clamp when set:
            clamping joints individually distorts the direction of travel whenever one joint saturates, and a
            distorted direction makes the integrator orbit its target instead of reaching it.
        clip_error: Clamp on the position error norm [m], so a far-away target becomes a straight-line approach.
        orientation_error: ``(num_envs, 3)`` world-frame rotation vector from the current to the desired orientation
            [rad]. Needs ``angular_jacobian``; ignored without it.
        angular_jacobian: ``(num_envs, 3, num_joints)`` angular Jacobian of the controlled body.
        orientation_weight: Weight ``w`` on the angular rows [-]. ``1.0`` treats a metre and a radian as equally
            costly; smaller values let the tool position win when the two conflict.
        clip_orientation_error: Clamp on the orientation error norm [rad], the angular counterpart of ``clip_error``.

    Returns:
        ``(num_envs, num_joints)`` joint displacement to add to the current joint positions [rad].
    """
    device = current_position.device
    error = target_position - current_position
    norm = torch.linalg.norm(error, dim=-1, keepdim=True).clamp(min=1e-9)
    error = error * torch.clamp(clip_error / norm, max=1.0)

    num_envs, num_joints = jacobian.shape[0], jacobian.shape[2]
    if orientation_error is not None and angular_jacobian is not None:
        orientation_norm = torch.linalg.norm(orientation_error, dim=-1, keepdim=True).clamp(min=1e-9)
        orientation_error = orientation_error * torch.clamp(clip_orientation_error / orientation_norm, max=1.0)
        task_jacobian = torch.cat([jacobian, orientation_weight * angular_jacobian], dim=1)  # (n, 6, d)
        task_error = torch.cat([error, orientation_weight * orientation_error], dim=-1)  # (n, 6)
    else:
        task_jacobian, task_error = jacobian, error

    rows = task_jacobian.shape[1]
    identity = torch.eye(rows, device=device, dtype=jacobian.dtype).expand(num_envs, rows, rows)
    jjt = task_jacobian @ task_jacobian.transpose(1, 2) + (damping**2) * identity
    # **This solve has two failures and they are different things, so they are named apart.** A positive damping makes
    # ``jjt`` positive definite for any *finite* Jacobian, so the only way it comes back non-finite is that the arm's
    # own state is — a coupled pad that has been squeezed out of its grip and diverged, measured on the tactile cycle
    # as 143 control steps of a finite, quiet hold (|velocity| under 0.02 rad/s) followed by every joint, the tool point
    # and the Jacobian being ``nan`` at once. ``torch.linalg.solve`` calls that "the input matrix is singular", which
    # sends a reader after the arm's pose instead of after the state that produced it, and it is not even consistent
    # about it: the same ``nan`` input *returns* ``nan`` on CPU and *raises* on CUDA. Checking the state here is what
    # makes the two devices agree, and the check is on a 3x3 or 6x6 reduction that this controller already pays a
    # host read for every step. What is left for the solve itself to fail on is a rank-deficient Jacobian at zero
    # damping, which is a different sentence and gets one.
    if not bool(torch.isfinite(jjt).all()):
        raise torch._C._LinAlgError(
            f"the arm's own state is not finite (the Jacobian reads "
            f"{'finite' if bool(torch.isfinite(task_jacobian).all()) else 'not finite'}), so no inverse-kinematics "
            f"step can be solved for it"
        )
    try:
        solved = solve_linear_system(jjt, task_error.unsqueeze(-1))  # (n, rows, 1)
    except torch._C._LinAlgError as singular:
        raise torch._C._LinAlgError(
            f"the damped solve is singular with a finite state: J Jᵀ + λ²I is positive definite for a positive "
            f"damping, and this one is {damping}"
        ) from singular
    dq = (task_jacobian.transpose(1, 2) @ solved).squeeze(-1)  # (n, num_joints)

    if posture_gain and q_current is not None and q_rest is not None:
        # J⁺ = Jᵀ (J Jᵀ + λ²I)⁻¹. The system is symmetric, so solving it against J itself gives (J Jᵀ + λ²I)⁻¹ J,
        # whose transpose is the damped pseudo-inverse.
        pseudo_inverse = solve_linear_system(jjt, task_jacobian).transpose(1, 2)  # (n, d, rows)
        identity_d = torch.eye(num_joints, device=device, dtype=jacobian.dtype).expand(num_envs, num_joints, num_joints)
        null_projection = identity_d - pseudo_inverse @ task_jacobian
        posture = (posture_gain * (q_rest - q_current)).unsqueeze(-1)  # (n, d, 1)
        dq = dq + (null_projection @ posture).squeeze(-1)

    dq = torch.clamp(dq, -max_joint_step, max_joint_step)
    if max_tool_step is not None:
        # The clamp is on the *linear* part only: it exists to bound how far the tool travels per step, and the
        # angular task carries no length.
        tool_delta = (jacobian @ dq.unsqueeze(-1)).squeeze(-1)  # (n, 3)
        speed = torch.linalg.norm(tool_delta, dim=-1, keepdim=True).clamp(min=1e-9)
        dq = dq * torch.clamp(max_tool_step / speed, max=1.0)
    return gain * dq

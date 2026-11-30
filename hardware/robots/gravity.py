"""The joint-space load gravity puts on an arm, and the command offset that cancels it.

A position servo is a **spring with no gravity model**: command a pose and the joints settle where the spring force
balances the load. Measured on this plant (see :mod:`hardware.robots.hold`), upstream's own Franka gains rest
**0.220 rad** below their command — **152 mm** at the tool — and the stiff scripted gains still rest **0.052 rad**
below theirs.

A *learned* policy can live with that. The arm's weight is part of the task, the images show where the hand really is,
and the same load is there in every episode and every layout. A **scripted plan** cannot: its IK computes a joint step
from where the joints *are*, the sag is a joint error the plan has no term for, and the tool then arrives where
gravity's balance says rather than where the waypoint is. Measured, that is not a small effect on this task — the
expert places the cube in **8 of 8** layouts on the compensated arm and **0 of 8** on the arm that carries its weight,
where its episodes end after 83-657 steps with the cube dropped.

What is missing is what a real position-controlled arm's joint controller supplies: a gravity model. The load on joint
``j`` is a first-moment sum over the arm's own bodies,

    tau_g[j] = g * sum_b m_b * (d p_b / d q_j)_vertical,

so it is computable from data the controller already holds — the per-body world Jacobians and the body masses — and it
is **verifiable against the plant it describes**, because at rest the actuator torque *is* the gravity load. Measured,
with the objects parked so nothing else can be touching the arm::

    arm                  max |tau_g - applied_torque|   max |tau_g/K - sag|
    stiff scripted (400/80)            0.0018 N.m              0.00014 rad
    physical (80/4)                    0.1747 N.m              0.00237 rad

The residual on the physical arm is its own ring: the servo is still moving at 8e-4 rad per window when the reading is
taken, and a 0.22 rad sag takes a long time to settle.

**Which Jacobian matters, and both are to hand.** Gravity acts at each body's **centre of mass**, so the sum needs the
COM-referenced Jacobian (``body_com_jacobian_w``, Newton's own ``eval_jacobian`` reference). The link-origin one
(``body_link_jacobian_w``, the Jacobian the tool point reads) differs by ``omega x r`` and misses the load on the
joints whose bodies rotate while their COM barely rises: measured on the same pose, it misses by up to **0.84 N.m** —
half the load on ``panda_joint5`` — which is why the compensator below reads the COM array and not the one the rest of
the controller uses.
"""

from __future__ import annotations

from typing import Sequence

import torch

__all__ = [
    "GRAVITY_LOAD_TOLERANCE",
    "carries_its_own_weight",
    "gravity_command_offset",
    "gravity_joint_torque",
]

GRAVITY_LOAD_TOLERANCE: float = 1.0e-3
"""Joint offset the plant must rest below its command by for the arm to count as carrying its weight [rad].

Measured on this plant: a compensated arm holds its command to **0.000 rad**, the physical robot rests **0.220 rad**
below it, and the stiff scripted gains still rest **0.052 rad** below. The threshold is two orders of magnitude under
the smaller of the loaded cases and above the settle measurement's own residual (8e-4 rad).
"""


def gravity_joint_torque(
    body_com_jacobian: torch.Tensor,
    body_mass: torch.Tensor,
    joint_ids: Sequence[int],
    *,
    gravity: float,
    body_offset: int = 1,
) -> torch.Tensor:
    """Returns the torque gravity puts on each selected joint, i.e. the torque an actuator must supply to hold [N·m].

    Args:
        body_com_jacobian: ``(num_envs, num_jacobian_bodies, 6, num_dofs)`` per-body world Jacobians referenced at
            each body's centre of mass (``body_com_jacobian_w``).
        body_mass: ``(num_envs, num_bodies)`` body masses [kg].
        joint_ids: Joint columns to keep, in the order the joint targets are expressed in.
        gravity: Gravity acceleration magnitude, positive [m/s^2].
        body_offset: Which body index the Jacobian's **first** row belongs to: ``1`` for a fixed-base arm, whose root
            body has no Jacobian row, and ``0`` for a floating one; see
            :func:`hardware.kinematics.resolve_jacobian_rows` for the same off-by-one.

    Returns:
        ``(num_envs, len(joint_ids))`` signed torque per joint [N·m]. Positive is the direction the joint's own
        coordinate increases in, so the sign follows the pose rather than the arm.

    Raises:
        ValueError: If the masses and the Jacobian do not describe the same bodies.

    Example:
        The load on a two-body arm whose second link lies along ``+x`` with its COM at ``r`` from the shoulder::

            tau = gravity_joint_torque(jac, mass, [0], gravity=9.81)   # -m * g * r, the shoulder must push back
    """
    columns = list(joint_ids)
    rows = int(body_com_jacobian.shape[1])
    if body_mass.shape[-1] < body_offset + rows:
        raise ValueError(
            f"body masses describe {body_mass.shape[-1]} bodies but the Jacobian's {rows} rows start at body "
            f"{body_offset}, which needs {body_offset + rows}: the two do not describe the same arm"
        )
    masses = body_mass[:, body_offset : body_offset + rows].unsqueeze(-1)
    vertical = body_com_jacobian[:, :, 2, :][..., columns]
    return float(gravity) * (masses * vertical).sum(dim=1)


def gravity_command_offset(
    body_com_jacobian: torch.Tensor,
    body_mass: torch.Tensor,
    joint_stiffness: torch.Tensor,
    joint_ids: Sequence[int],
    *,
    gravity: float,
    body_offset: int = 1,
) -> torch.Tensor:
    """Returns the joint-position offset that cancels gravity at a position servo's command [rad].

    A position servo tracks its command with ``tau = K (q_cmd - q)``, so it rests at ``q = q_cmd - tau_g / K``.
    Commanding ``q_cmd + tau_g / K`` puts the joints where the command asked for, and that is the whole of the
    compensation: nothing is added to the plant, and the plant's own weight is untouched — the offset is the pose it
    would have rested at anyway, moved into the command.

    Args:
        body_com_jacobian: ``(num_envs, num_jacobian_bodies, 6, num_dofs)`` COM-referenced world Jacobians.
        body_mass: ``(num_envs, num_bodies)`` body masses [kg].
        joint_stiffness: ``(num_envs, num_joints)`` the gains the simulation holds [N·m/rad].
        joint_ids: Joint columns to keep, in command order.
        gravity: Gravity acceleration magnitude, positive [m/s^2].
        body_offset: Which body index the Jacobian's first row belongs to; see :func:`gravity_joint_torque`.

    Returns:
        ``(num_envs, len(joint_ids))`` offset to add to the commanded joint positions [rad].
    """
    columns = list(joint_ids)
    torque = gravity_joint_torque(
        body_com_jacobian, body_mass, columns, gravity=gravity, body_offset=body_offset
    )
    return torque / joint_stiffness[:, columns]


def carries_its_own_weight(
    commanded: torch.Tensor,
    held: torch.Tensor,
    *,
    tolerance: float = GRAVITY_LOAD_TOLERANCE,
) -> bool:
    """Returns whether a plant's servo rests far enough below its command to be holding the arm's weight.

    The property a compensator has to know and a *config* cannot be trusted for: the flag that asks for a weightless
    arm is a request, and this plant has already been through a release where that request was silently dropped. What
    the servo *did* is the measurement — the environment holds a pose and records where the arm came to rest
    (``MoveCupEnv.arm_hold_joint_pos``), so the two tensors here are read from the plant itself.

    Args:
        commanded: ``(..., num_joints)`` pose the plant was commanded to hold [rad].
        held: ``(..., num_joints)`` pose it rested at [rad].
        tolerance: Offset at or below which the arm counts as weightless [rad]; see :data:`GRAVITY_LOAD_TOLERANCE`.

    Returns:
        True when the largest joint offset exceeds the tolerance.
    """
    return bool((commanded - held).abs().max() > float(tolerance))

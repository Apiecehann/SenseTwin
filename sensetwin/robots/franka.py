"""The Franka Emika Panda with its parallel gripper.

The articulation config is upstream's — there is no Newton-specific Franka variant anywhere in ``isaaclab_assets``,
because only the *physics* block changes between backends. What this module adds is the part tasks kept re-deriving:

* the **name expressions** every term addresses the robot by (``panda_joint.*``, ``panda_finger.*``, ``panda_hand``);
* the **grasp-ready configuration**, so a task can initialise the arm in a pose that can actually reach a table-top
  object instead of an arbitrary zero pose;
* the **spawn variants** the asset has to be composed with (:data:`FRANKA_SPAWN_VARIANTS`), which is where the
  physics payload and therefore the gripper's mimic constraint are chosen;
* one function that assembles the config, with the USD path left to the caller so that this module never depends on
  the asset cache.

Joint limits, gearing and the gripper's open value come from the USD; the numbers here are joint *positions* in
radians (or metres for the prismatic fingers), matching the reference task's configuration. The hand's own measured
geometry — where the pads, the palm and the tool point sit — is :mod:`sensetwin.robots.franka_hand` and is re-exported
here so that a task keeps importing one module.
"""

from __future__ import annotations

from typing import Any

from sensetwin.robots.franka_hand import (
    FRANKA_FINGER_MIDPOINT_HAND_Z,
    FRANKA_PAD_FACE_BELOW_TOOL,
    FRANKA_PAD_FACE_MID,
    FRANKA_PAD_HALF_SPAN_SIDE,
    FRANKA_PALM_LOWEST_BELOW_TOOL,
    FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE,
    top_grasp_max_straddling_height,
    top_grasp_palm_clearance,
    top_grasp_patch,
)
from sensetwin.sim.backends import FRANKA_PANDA_CFG, FRANKA_PANDA_HIGH_PD_CFG, ArticulationCfg, MujocoRigidBodyPropertiesCfg, UsdPhysicsRigidBodyCfg

__all__ = [
    "FRANKA_ARM_JOINT_EXPR",
    "FRANKA_EE_BODY",
    "FRANKA_FINGER_MIDPOINT_HAND_Z",
    "FRANKA_GRASP_READY_JOINT_POS",
    "FRANKA_GRIPPER_JOINT_EXPR",
    "FRANKA_GRIPPER_OPEN_Q",
    "FRANKA_PAD_FACE_BELOW_TOOL",
    "FRANKA_PAD_FACE_MID",
    "FRANKA_PAD_HALF_SPAN_SIDE",
    "FRANKA_PALM_LOWEST_BELOW_TOOL",
    "FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE",
    "FRANKA_SCRIPTED_DAMPING",
    "FRANKA_SCRIPTED_GRAVCOMP",
    "FRANKA_SCRIPTED_STIFFNESS",
    "FRANKA_SIDE_READY_JOINT_POS",
    "FRANKA_SPAWN_VARIANTS",
    "franka_joint_summary",
    "franka_panda_cfg",
    "franka_panda_scripted_cfg",
    "top_grasp_max_straddling_height",
    "top_grasp_palm_clearance",
    "top_grasp_patch",
]

FRANKA_ARM_JOINT_EXPR: str = "panda_joint.*"
"""Name expression matching the seven revolute arm joints."""

FRANKA_GRIPPER_JOINT_EXPR: str = "panda_finger.*"
"""Name expression matching the two prismatic finger joints."""

FRANKA_EE_BODY: str = "panda_hand"
"""Body used as the end effector."""

FRANKA_GRIPPER_OPEN_Q: float = 0.04
"""Finger joint position when the gripper is fully open [m]."""

FRANKA_GRIPPER_CLOSED_Q: float = 0.0
"""Finger joint position when the gripper is fully closed [m]."""

FRANKA_SPAWN_VARIANTS: dict[str, str] = {"Physics": "mujoco", "Colliders": "primitives"}
"""The asset's variant selection, which is part of the physics rather than of its appearance.

**``Physics: mujoco`` is the one that makes the gripper a parallel gripper.** The flat asset's passive follower
(``panda_finger_joint2``) has no drive of its own: it is moved by an equality constraint the ``payloads/Physics/mujoco``
layer authors, and Newton has no mimic concept of its own, so a run on the ``physx`` payload — the default the asset
declares for its PhysX consumers — leaves that finger free. Measured on this stack, the physx payload's follower moved
between 0.0001 and 0.038 m against a 0.04 command, the two pads closed to a **36 mm** gap instead of the **75.6 mm**
they open to, and one of them pressed the cube's *top* face; the mujoco payload holds both joints at 0.0399999 and the
pads 75.6 mm apart. ``Colliders: primitives`` is upstream's own default: it keeps an arm, palm and jaw collider on
every link, which is the contact surface the Legacy asset also had.
"""

FRANKA_GRASP_READY_JOINT_POS: dict[str, float] = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.569,
    "panda_joint3": 0.0,
    "panda_joint4": -2.810,
    "panda_joint5": 0.0,
    "panda_joint6": 3.037,
    "panda_joint7": 0.741,
    "panda_finger_joint.*": FRANKA_GRIPPER_OPEN_Q,
}
"""Joint configuration the arm starts in: the classic Panda reach-down pose, gripper open [rad, m]."""

FRANKA_SIDE_READY_JOINT_POS: dict[str, float] = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.300,
    "panda_joint3": 0.0,
    "panda_joint4": -1.600,
    "panda_joint5": 0.0,
    "panda_joint6": 1.800,
    "panda_joint7": 0.741,
    "panda_finger_joint.*": FRANKA_GRIPPER_OPEN_Q,
}
"""Starting pose for a **side** grasp: less elbow, less wrist flip, so the hand can point horizontally [rad, m].

**The starting pose decides which IK branch exists, and the reach-down pose has no side-grasp branch.** With the arm
starting there, the wrist turns through about 100 degrees towards a horizontal hand and then stops dead: `panda_joint6`
lands on its hard upper limit (+3.753, where the shipped pose starts it at +3.037, leaving 0.72 rad) and `panda_joint4`
runs down to its lower one. The residual was **382-680 mrad (22-39 degrees)**, and it was flat — 577.5, 577.3, 577.3
mrad over thirty steps — which is the signature of a saturated joint rather than slow convergence.

Measured by starting the arm from candidate poses and running the aim phase, with the same target and the same controller:
this pose reaches **28.5 mrad**, against 433 mrad for a deeper-elbow variant and 382-680 mrad for the shipped one. The
threshold for "aimed" is 150 mrad, so it is the only candidate that actually arrives. `panda_joint4` still saturates
here, which is fine — the hand gets where it needs to be first, and the point is that a reachable branch exists at all.
"""


def franka_panda_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    usd_path: str | None = None,
    joint_pos: dict[str, float] | None = None,
    disable_gravity: bool = False,
) -> ArticulationCfg:
    """Returns the Franka Panda articulation config.

    Args:
        prim_path: Prim path of the robot.
        usd_path: USD file to spawn. ``None`` keeps upstream's declared path (a remote Nucleus URL), which is what
            the pure tests use; a run passes the path resolved from the local asset cache.
        joint_pos: Initial joint positions; defaults to :data:`FRANKA_GRASP_READY_JOINT_POS`.
        disable_gravity: Whether to compensate the arm's own weight, i.e. run this arm **weightless**; see
            :data:`FRANKA_SCRIPTED_GRAVCOMP` for the mechanism and :func:`franka_panda_scripted_cfg` for the other
            half of the pair. Off by default: an arm that carries its own weight is the task.

    Returns:
        The articulation config, with rigid-body properties set and the initial state applied.
    """
    return _spawned(
        FRANKA_PANDA_CFG.copy(), prim_path, usd_path, joint_pos, disable_gravity
    )


FRANKA_SCRIPTED_STIFFNESS: float = 400.0
"""Joint stiffness for the stiff, differential-IK arm [N·m/rad].

Upstream ships the physical arm at **80.0** (with damping 4.0), which is too soft to hold a configuration away from
its rest pose: measured, the arm travelled about three times the commanded tool step, in the direction of gravity,
and reached the table within ~15 control steps. 400/80 is upstream's own ``FRANKA_PANDA_HIGH_PD_CFG``, documented
there as "useful for task-space control using differential IK" — which is exactly what a scripted grasp needs.
"""

FRANKA_SCRIPTED_DAMPING: float = 80.0
"""Joint damping for scripted/differential-IK control [N·m·s/rad]; see :data:`FRANKA_SCRIPTED_STIFFNESS`."""

FRANKA_SCRIPTED_GRAVCOMP: float = 1.0
"""Per-body gravity compensation for scripted control [-]; ``1.0`` cancels the arm's own weight.

.. warning::
    The obvious-looking ``PhysxRigidBodyCfg(disable_gravity=True)`` does **nothing** on the Newton path — it
    writes a PhysX-era attribute (``physics:disableGravity``) that the MuJoCo model builder never reads. Measured on
    this stack, with the arm holding its default pose at 400/80::

        scripted  (disable_gravity=True)  max joint error 0.052 rad, steady effort 23.0 N·m
        physical  (upstream 80/4)         max joint error 0.220 rad, steady effort 20.3 N·m
        scene gravity = (0, 0, 0)         max joint error 0.000 rad, steady effort  0.0 N·m

    i.e. the arm the "weightless" flag was supposed to lighten was carrying its full weight all along, and the flag
    was silently dropped. Newton expresses this per body instead, as MuJoCo's ``mjc:gravcomp``, which is what
    :func:`franka_panda_scripted_cfg` sets. Compensating the arm *per body* matters: zeroing the **scene** gravity
    vector would make the cups weightless too, and a cup that does not rest on the table cannot be picked up.
"""


def franka_panda_scripted_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    usd_path: str | None = None,
    joint_pos: dict[str, float] | None = None,
    disable_gravity: bool = True,
) -> ArticulationCfg:
    """Returns a Franka config stiff enough for scripted differential-IK control.

    **This is the task's arm, and it carries its own weight.** Upstream's own ``FRANKA_PANDA_HIGH_PD_CFG`` gains plus no
    gravity compensation is what ``robot_high_pd`` selects, for every controller: measured on the cube task, the
    scripted expert solves **8 of 8** layouts on it three runs running and **50 of 52** over a 32-environment
    collection, where the soft 80/4 arm is a lottery (the same command on the same eight seeds solved 5, 0 and 0 of 8)
    and a *collection* on it produced nothing. The stiff arm's contact chain is what makes a demonstration repeatable;
    the arm's weight is the task, and the expert models it (:mod:`hardware.robots.gravity`).

    .. warning::
        With ``disable_gravity=True`` this makes the arm **weightless**, which is a change in physics, not just in
        gains: it is the expert's *tuning* arm, and it is a diagnostic rather than a task. A scripted controller has no
        gravity model of its own, so on an arm that carries a weight it sags wherever the script asked it to hold
        still — which is what :mod:`hardware.robots.gravity` supplies, and why the weightless arm is no longer the one
        a demonstration is collected on. The weight is removed with Newton's per-body ``mjc:gravcomp``, **not** with
        ``PhysxRigidBodyCfg(disable_gravity=True)``, which the Newton path ignores — see
        :data:`FRANKA_SCRIPTED_GRAVCOMP` for the measurement. Only the robot is compensated; the objects keep their
        weight and still rest on the table.

    Args:
        prim_path: Prim path of the robot.
        usd_path: USD file to spawn. ``None`` keeps upstream's declared path.
        joint_pos: Initial joint positions; defaults to :data:`FRANKA_GRASP_READY_JOINT_POS`.
        disable_gravity: Whether to compensate the robot's own weight.

    Returns:
        The articulation config.
    """
    return _spawned(
        FRANKA_PANDA_HIGH_PD_CFG.copy(),
        prim_path,
        usd_path,
        joint_pos,
        disable_gravity,
    )


def _rigid_props(disable_gravity: bool) -> Any:
    """Returns the rigid-body properties one of this module's two arms is spawned with.

    Args:
        disable_gravity: Whether the arm's own weight is cancelled per body.

    Returns:
        ``mjc:gravcomp`` at :data:`FRANKA_SCRIPTED_GRAVCOMP`, or upstream's plain PhysX-era rigid-body properties.
    """
    if disable_gravity:
        return MujocoRigidBodyPropertiesCfg(gravcomp=FRANKA_SCRIPTED_GRAVCOMP)
    return UsdPhysicsRigidBodyCfg()


def _spawned(
    cfg: ArticulationCfg,
    prim_path: str,
    usd_path: str | None,
    joint_pos: dict[str, float] | None,
    disable_gravity: bool,
) -> ArticulationCfg:
    """Applies the spawn, rigid-body and initial-state half the two factories share.

    Shared rather than repeated because the two arms differ only in which upstream config they clone; the spawn's
    variants, the USD override and the initial state are statements about *this* project either way.

    Args:
        cfg: The cloned upstream config to modify in place.
        prim_path: Prim path of the robot.
        usd_path: USD file to spawn, or ``None`` for upstream's declared path.
        joint_pos: Initial joint positions, or ``None`` for :data:`FRANKA_GRASP_READY_JOINT_POS`.
        disable_gravity: Whether to compensate the arm's own weight.

    Returns:
        The same config.
    """
    cfg.prim_path = prim_path
    cfg.spawn.variants = dict(FRANKA_SPAWN_VARIANTS)
    if usd_path is not None:
        cfg.spawn.usd_path = usd_path
    cfg.spawn.rigid_props = _rigid_props(disable_gravity)
    if joint_pos is not None:
        cfg.init_state.joint_pos = dict(joint_pos)
    else:
        cfg.init_state.joint_pos = dict(FRANKA_GRASP_READY_JOINT_POS)
    return cfg


def franka_joint_summary(cfg: ArticulationCfg) -> dict[str, Any]:
    """Returns a small, JSON-able summary of a Franka config, for run metadata.

    Args:
        cfg: An articulation config produced by :func:`franka_panda_cfg`.

    Returns:
        Prim path, declared USD path and initial joint positions.
    """
    return {
        "prim_path": cfg.prim_path,
        "usd_path": cfg.spawn.usd_path,
        "init_joint_pos": dict(cfg.init_state.joint_pos or {}),
    }

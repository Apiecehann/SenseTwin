"""The Franka Emika Panda with its parallel gripper.

The articulation config is upstream's — there is no Newton-specific Franka variant anywhere in ``isaaclab_assets``,
because only the *physics* block changes between backends. What this module adds is the part tasks kept re-deriving:

* the **name expressions** every term addresses the robot by (``panda_joint.*``, ``panda_finger.*``, ``panda_hand``);
* the **grasp-ready configuration**, so a task can initialise the arm in a pose that can actually reach a table-top
  object instead of an arbitrary zero pose;
* one function that assembles the config, with the USD path left to the caller so that this module never depends on
  the asset cache.

Joint limits, gearing and the gripper's open value come from the USD; the numbers here are joint *positions* in
radians (or metres for the prismatic fingers), matching the reference task's configuration.
"""

from __future__ import annotations

from typing import Any

from deps import (
    FRANKA_PANDA_CFG,
    FRANKA_PANDA_HIGH_PD_CFG,
    ArticulationCfg,
    MujocoRigidBodyPropertiesCfg,
    RigidBodyPropertiesCfg,
)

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
    "FRANKA_TOOL_POINT_HAND_Z",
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

FRANKA_FINGER_MIDPOINT_HAND_Z: float = 0.0584
"""The tool point's ``z`` in the hand body's own frame [m].

The hand's frame has ``+z`` out of the flange toward the fingers and the jaws open along ``±y``, so the tool point this
project controls sits this far down ``+z`` with nothing on the other two axes. Measured off the live articulation over a
whole top-down cycle: every step reports the finger midpoint at hand-frame
``(0, 0, 0.0584)`` to within 0.1 mm, from the approach through the release. That is what makes a camera bolted to the
hand hold the same point in frame whatever the arm does — see the shipped ``wrist`` entry's ``eye``
(``docs/04-hardware`` §13.1).
"""

FRANKA_PALM_LOWEST_BELOW_TOOL: float = 0.00757
"""The palm's lowest collision vertex, **below the tool point**, in a top-down grasp pose [m].

The tool point this project controls is the midpoint of the two finger *origins*, which sit at the bottom of the palm —
so this is the whole of the hand's thickness between what is aimed and what can hit something. It is measured off the
hand's own collision mesh in the grasp pose and re-measured at **−7.57 mm** on this box's USD; it is what
:data:`tasks.move_cup.cfg.GRASP_HAND_CLEARANCE` is not.
"""

FRANKA_PAD_FACE_BELOW_TOOL: tuple[float, float] = (0.03617, 0.05373)
"""The pads' flat inner contact face, as ``(top, bottom)`` below the tool point, top-down grasp [m].

17.56 mm tall, and that is the whole of it: a pad contacts the object over this span and nowhere else. Measured from the
left finger's vertices within 2 mm of its innermost plane, which is the tolerance at which the face resolves to the
**17.4 x 17.6 mm** rectangle; looser tolerances start including the pad's bevels, tighter ones report a corner. See
:func:`hardware.robots.franka.top_grasp_patch` for the consequence.
"""

FRANKA_PALM_LOWEST_BELOW_TOOL_SIDE: float = 0.032
"""The palm's lowest collision vertex below the tool point in a **side** grasp pose [m] — 32 mm, not 7.57.

The hand is rotated a quarter turn, so the body that has to clear the table is a different edge of the same palm.
"""

FRANKA_PAD_HALF_SPAN_SIDE: tuple[float, float] = (0.011, 0.010)
"""A side grasp's pads span ``h - 11 .. h + 10`` mm around the tool height [m].

A side grasp closes *along* the approach axis, so its pads sit beside the finger origins rather than hanging below them:
the contact height **is** the tool height, which is what makes a side grasp the only way to choose the height freely.
"""


FRANKA_PAD_FACE_MID: float = 0.04495
"""The pads' flat contact face's **midpoint** below the tool point [m] — ``(36.17 + 53.73) / 2``.

The height at which the object's centre of mass ends up when the face is centred on it, which makes this the tool height
above a goal at which an object is *released* where it is meant to end up. See
:data:`tasks.move_cup.cfg.MoveCupCfg.place_z_offset`.
"""


def top_grasp_max_straddling_height() -> float:
    """Returns the tallest object whose **centre of mass can be at the middle of the pads' face** in a top grasp [m].

    The requirement is that the pads' contact face can *reach* the mass the object hangs from with the palm still clear
    of the object's top: the face's midpoint is **44.95 mm** below the tool point, so putting it on the centre of mass
    puts the palm's lowest vertex ``44.95 - 7.57 =`` **37.38 mm** above it — and that is the whole half-height budget of
    the object the palm must clear:

    ``2 * (0.04495 - 0.00757) = 74.76 mm``

    **This is the centred bound, and it is not the same as the tangent one.** The patch's lowest edge reaches
    ``53.73 mm`` below the tool point, so an object up to ``2 * (53.73 - 7.57) = 92.3 mm`` tall can have its centre of
    mass *touched* by that edge — with the object's weight hanging from the very bottom of the pads and the palm at zero
    clearance. Neither is useful: the proxy cylinder is 90 mm, so it is inside the tangent bound and outside the centred
    one, and at the lowest height its palm allows (52.57 mm) the patch reaches just **1.16 mm** below its centre of mass.

    Derived rather than written down, because both measured constants are the hand's.

    **And an object short enough to clear the palm is better grasped past this bound than at it**, which is the cube's
    case rather than this function's: with the whole face above the mass the object hangs from the grip, and with the
    face crossing the mass it balances on it. Measured on the 60 mm cube at the **material's own** viscosity, moving the
    face's lower edge from 5.73 mm below the mass to on it takes the object's slide over the first 60 steps of the lift
    from **10.63 to 6.38 mm** (`tasks.kit.CUBE_GRASP_CLEARANCE`) — and at the **29.76 Pa s** a sheet that carries an
    object states, those two heights read **0.69** and **0.71 mm** and the whole turn at most **1.08 deg**, so what the
    height moves is where the pads hold the object and not how well the gel holds it (both arms and the seven-height
    sweep are in `tasks.kit`). The bound is a *palm* bound and not a statement that a patch above the mass is wrong:
    for a tall object the same reading is what loads the palm, the 90 mm proxy cylinder cannot be reached that way at
    all, and the 48 mm arm that tries loads the palm in **8 of 8** cycles at **103.2-307.8 N** where the **81.17 mm**
    this task now derives for that object — its own top bite — reads **0 of 8** and **0.0 N**
    (:func:`top_grasp_palm_clearance` carries the pair).

    Returns:
        The maximum object height [m].
    """
    top, bottom = FRANKA_PAD_FACE_BELOW_TOOL
    return 2.0 * (FRANKA_PAD_FACE_MID - FRANKA_PALM_LOWEST_BELOW_TOOL)

def top_grasp_patch(tool_height: float) -> tuple[float, float]:
    """Returns the pads' contact span about the object's centre of mass for a top grasp at ``tool_height`` [m].

    Args:
        tool_height: Height of the tool point above the object's centre of mass [m].

    Returns:
        ``(low, high)``, the face's lowest and highest points relative to the centre of mass [m]. The patch straddles
        the centre of mass when ``low <= 0 <= high``.
    """
    top, bottom = FRANKA_PAD_FACE_BELOW_TOOL
    return tool_height - bottom, tool_height - top


def top_grasp_palm_clearance(tool_height: float, half_height: float) -> float:
    """Returns how far the palm's underside clears the object's top face for a top grasp [m].

    Negative means the palm is *inside* the object, which no jaw sensor can see: it renders as both jaws reading 0.0 N
    while the object is driven down, and it is measured — over the eight pinned layouts
    ``tools/diag_grasp.py --cup-spawn-mode proxy --repeat 8 --noise 0.030 --seed 7`` samples, the proxy cylinder at a
    **48 mm** tool height loads the palm in **8 of 8** cycles at **103.2-307.8 N** and never lets the close finish
    (the fingers are still closing at the end of the lift in **0 of 8**), where the **81.17 mm** the task now derives
    for that object is **0 of 8** and **0.0 N**. The three heights that object has been grasped at all *place* it in
    **8 of 8**, so what this field moves here is a collision the jaw sensors cannot see and not a score; the **2 of 8**
    this docstring used to quote for the **55 mm** the config then shipped, and the **5** it quoted at 48 mm, do not
    reproduce on the shipped code — the same eight layouts read **3 of 8** of palm contact there (`docs/04-hardware`
    §5.4, and `tests/tasks/test_move_cup_mode_geometry.py` for the geometry the three heights differ by).

    Args:
        tool_height: Height of the tool point above the object's centre of mass [m].
        half_height: Half the object's height [m].

    Returns:
        Clearance above the object's top [m]; negative is a collision.
    """
    return tool_height - FRANKA_PALM_LOWEST_BELOW_TOOL - half_height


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
    cfg = FRANKA_PANDA_CFG.copy()
    cfg.prim_path = prim_path
    if usd_path is not None:
        cfg.spawn.usd_path = usd_path
    cfg.spawn.rigid_props = (
        MujocoRigidBodyPropertiesCfg(gravcomp=FRANKA_SCRIPTED_GRAVCOMP)
        if disable_gravity
        else RigidBodyPropertiesCfg()
    )
    cfg.init_state.joint_pos = dict(joint_pos if joint_pos is not None else FRANKA_GRASP_READY_JOINT_POS)
    return cfg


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
    The obvious-looking ``RigidBodyPropertiesCfg(disable_gravity=True)`` does **nothing** on the Newton path — it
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
        ``RigidBodyPropertiesCfg(disable_gravity=True)``, which the Newton path ignores — see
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
    cfg = FRANKA_PANDA_HIGH_PD_CFG.copy()
    cfg.prim_path = prim_path
    if usd_path is not None:
        cfg.spawn.usd_path = usd_path
    cfg.spawn.rigid_props = (
        MujocoRigidBodyPropertiesCfg(gravcomp=FRANKA_SCRIPTED_GRAVCOMP)
        if disable_gravity
        else RigidBodyPropertiesCfg()
    )
    cfg.init_state.joint_pos = dict(joint_pos if joint_pos is not None else FRANKA_GRASP_READY_JOINT_POS)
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

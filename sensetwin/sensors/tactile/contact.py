"""Contact sensing on the gripper.

A parallel-jaw grasp is a *contact* event, and nothing else in the framework can see one: joint state says where the
fingers are, not whether they are touching anything. Without it a scripted grasp is open-loop, and the difference
between "the jaws closed on the cup" and "the jaws closed on empty space next to it" is invisible to the controller.

Body-level sensing, not shape-level. The Newton contact sensor also supports per-shape primitives, but the question
the task asks is "which jaw is touching something", and a jaw is a body. Shape-level would split each finger into
several channels and make the observation's dimension depend on the collision geometry of the asset — a coupling worth
avoiding in an observation-scaling study, where the observation surface is the independent variable.

No filter expression. With none, the sensor reports the **net** contact force on each sensing body from everything it
touches, which is what a grasp check wants: the magnitude is non-zero exactly when the jaw touches the cup, the table,
or anything else. Naming the cup as a filter partner would make the signal selective, and it would also make the
sensor's output depend on a prim path that the asset cache owns.

**The hand is a second sensing body, and it is not a refinement.** A jaw-only sensor is blind to the palm by
construction, so a palm collision appears as *both jaws reading zero while the cup is driven through the table* — a
failure with no signature in any signal the controller has. Two failures occur at the same grasp heights, rocking
(alternating jaw forces) and a suspected palm event (nothing on either jaw), and only the first is measurable without
this. The hand sensor is what makes the second one visible, and it is why the module exposes two sensing bodies rather
than one.
"""

from __future__ import annotations

from typing import Any

from sensetwin.sim.backends import ContactSensorCfg

from sensetwin.sensors.kinds import CONTACT_FIELDS, SensorCfg, SensorKind

__all__ = [
    "CONTACT_KIND",
    "ContactKind",
    "FINGER_BODIES",
    "FINGER_BODY_EXPR",
    "FINGER_COUNT",
    "HAND_BODY_EXPR",
    "HAND_COUNT",
    "body_contact_cfg",
    "finger_contact_cfg",
    "hand_contact_cfg",
]

FINGER_BODY_EXPR: str = "panda_.*finger"
"""Name expression matching the two gripper jaws (``panda_leftfinger``, ``panda_rightfinger``).

Deliberately *not* the joint expression ``panda_finger.*``: this one is matched against body names, and the two
expressions happen to select the same two objects for this robot — an accident that stops being true the moment an
asset names its finger joints differently from its finger links. It is a regular expression wherever it is used, both
against the body names a task resolves and against the full prim paths the contact sensor selects
(:func:`body_contact_cfg`).
"""

FINGER_BODIES: tuple[str, ...] = ("panda_leftfinger", "panda_rightfinger")
"""The two jaws by *literal* body name, in the order :data:`hardware.kinematics.finger_tool_point` averages them.

Spelled out beside the regular expression rather than derived from it, because the two are not interchangeable at every
call site: this one identifies the jaws to Newton at scene-build time, where no name resolution is available, and a
regex there would have to be re-implemented against raw prim paths. A registry that silently selects one jaw instead
of two is the failure this constant exists to make impossible — ``deps.newton_contact`` raises when a name matches no
shape, and the two names are asserted against the expression in the tests.
"""

FINGER_COUNT: int = 2
"""Number of sensing bodies the finger expression resolves to, and therefore the jaw observation's dimension."""

HAND_BODY_EXPR: str = "panda_hand"
"""Name expression matching the palm, which is the body that collides with an object's rim.

Singular and exact rather than a pattern: the Franka's palm is one body, and a pattern that also matched the fingers
would turn a palm collision into the same signal as a grasp.
"""

HAND_COUNT: int = 1
"""Number of sensing bodies the hand expression resolves to."""


def body_contact_cfg(
    body_expr: str,
    robot_prim_path: str = "{ENV_REGEX_NS}/Robot",
    *,
    history_length: int = 0,
    force_threshold: float | None = None,
    update_period: float = 0.0,
) -> ContactSensorCfg:
    """Returns a contact sensor config for one body expression.

    The sensor's prim path is the robot's, then **any depth**, then the expression:
    ``{ENV}/Robot/.*panda_hand``. That is what a body expression has to be here rather than a fixed path, because the
    sensor matches the regex against the bodies' **full prim paths** and an asset is free to nest its links (the flat
    Panda mounts every link under the previous one, so its palm is ``.../Robot/Geometry/panda_link0/.../panda_hand``
    while the Legacy asset's was ``.../Robot/panda_hand``). Upstream matches with ``re.fullmatch``, so the leading
    ``.*`` widens the path without weakening the *name*: ``panda_hand`` still selects the palm alone and not the jaws
    that hang beneath it.

    Args:
        body_expr: Name expression for the sensing bodies, relative to the robot prim at any depth.
        robot_prim_path: Prim path of the robot, before the ``{ENV_REGEX_NS}`` expansion.
        history_length: Frames of force history to keep [-]. ``0`` keeps the sensor stateless, which is what an
            observation term wants: a history buffer is a second, silently different observation surface.
        force_threshold: Force below which a contact is treated as no contact [N]. ``None`` keeps the raw force, so
            the controller sees the magnitude rather than a thresholded bit.
        update_period: How often the sensor refreshes [s]. ``0.0`` means every simulation step, which is the only
            setting that cannot miss a contact that starts and ends inside one control step.

    Returns:
        The sensor config, ready to be placed in a scene.
    """
    return ContactSensorCfg(
        prim_path=f"{robot_prim_path}/.*{body_expr}",
        update_period=float(update_period),
        history_length=int(history_length),
        track_air_time=False,
        force_threshold=force_threshold,
        debug_vis=False,
    )


def finger_contact_cfg(
    robot_prim_path: str = "{ENV_REGEX_NS}/Robot",
    body_expr: str = FINGER_BODY_EXPR,
    *,
    history_length: int = 0,
    force_threshold: float | None = None,
    update_period: float = 0.0,
) -> ContactSensorCfg:
    """Returns the gripper jaws' contact sensor config.

    Args:
        robot_prim_path: Prim path of the robot, before the ``{ENV_REGEX_NS}`` expansion.
        body_expr: Name expression for the sensing bodies; defaults to the two jaws.
        history_length: Frames of force history to keep [-].
        force_threshold: Force below which a contact is treated as no contact [N].
        update_period: How often the sensor refreshes [s].

    Returns:
        The sensor config, ready to be placed in a scene.
    """
    return body_contact_cfg(
        body_expr,
        robot_prim_path,
        history_length=history_length,
        force_threshold=force_threshold,
        update_period=update_period,
    )


def hand_contact_cfg(
    robot_prim_path: str = "{ENV_REGEX_NS}/Robot",
    body_expr: str = HAND_BODY_EXPR,
    *,
    history_length: int = 0,
    force_threshold: float | None = None,
    update_period: float = 0.0,
) -> ContactSensorCfg:
    """Returns the palm's contact sensor config.

    Args:
        robot_prim_path: Prim path of the robot, before the ``{ENV_REGEX_NS}`` expansion.
        body_expr: Name expression for the sensing body; defaults to the palm.
        history_length: Frames of force history to keep [-].
        force_threshold: Force below which a contact is treated as no contact [N].
        update_period: How often the sensor refreshes [s].

    Returns:
        The sensor config, ready to be placed in a scene.
    """
    return body_contact_cfg(
        body_expr,
        robot_prim_path,
        history_length=history_length,
        force_threshold=force_threshold,
        update_period=update_period,
    )


# ------------------------------------------------------------------------------------------------------------
# The contact kind: what a `kind: contact` entry is to the rest of the framework.
# ------------------------------------------------------------------------------------------------------------


class ContactKind(SensorKind):
    """The contact kind: a sensor whose entry is the **body expression** it senses, and which offers no role.

    The row :func:`sensetwin.sensors.kinds.sensor_kind` hands back for ``kind: contact``. It is the kind that makes the
    registry a mechanism rather than a camera special case, and it is the *second* one on purpose: a further kind adds a
    row here, a field set in :mod:`sensetwin.sensors.kinds`, and nothing anywhere else.

    **It offers no roles**, and that is the kind's own statement rather than an omission: a jaw reading is not a picture
    a study may decline. The controller's grip check reads it — the difference between "the jaws closed on the cup" and
    "the jaws closed on empty space next to it" has no other signature — so a contact sensor is built because it was
    declared, and a role stated for one is refused by name
    (:meth:`sensetwin.sensors.kinds.SensorCfg.__post_init__`).
    """

    name = "contact"
    fields = CONTACT_FIELDS
    roles = ()

    def field(self, name: str) -> str:
        """Returns the scene entity one contact entry becomes: the sensor's own name.

        A contact sensor has no prefix to add — the entity *is* the name, which is what a reader asks the scene for
        (``env.scene["hand_contact"]``) — and the name has already been checked as a name by
        :meth:`sensetwin.sensors.kinds.SensorCfg.__post_init__`.
        """
        return name

    def build(self, entry: SensorCfg, **context: Any) -> ContactSensorCfg:
        """Returns the contact sensor config one entry becomes.

        Args:
            entry: The contact entry: which bodies it senses, and how.
            **context: ``robot_prim_path``, the prim path the sensing bodies are resolved under — the one thing a file
                cannot state, because it is where the *scene* spawns the robot rather than a fact about the sensor. Left
                out, :func:`body_contact_cfg`'s own default stands, which is what the kit's scene spawns.

        Returns:
            The contact sensor config, ready to be written into a scene as this entry's field.

        Raises:
            ValueError: If the entry states no ``bodies``, which would be a sensor watching nothing: a prim path with no
                body expression under it matches no shape, and ``deps.newton_contact`` refuses that later with a message
                about a name that matched nothing rather than about the setting that was left out.
        """
        bodies = str(entry.bodies or "").strip()
        if not bodies:
            raise ValueError(
                f"contact sensor {entry.name!r} states no `bodies`; a contact sensor senses the bodies a name expression "
                f"matches, relative to the robot (`panda_.*finger`, `panda_hand`)"
            )
        robot = {"robot_prim_path": str(context["robot_prim_path"])} if "robot_prim_path" in context else {}
        return body_contact_cfg(
            bodies,
            **robot,
            history_length=int(entry.history_length),
            force_threshold=entry.force_threshold,
            update_period=0.0 if entry.update_period is None else float(entry.update_period),
        )


CONTACT_KIND: ContactKind = ContactKind()
"""The contact kind, as the registry holds it [-]; see :class:`ContactKind`."""

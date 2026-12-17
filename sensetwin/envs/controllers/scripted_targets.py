"""Where each phase's tool target comes from, and the one constant its readers share.

``_TargetsMixin`` reads the object's positions, rotations and axes and turns the active phase into a
tool point to drive to, re-aiming in the plane for a live one. ``SIDE_TOOL_REACH`` is stated here
rather than beside the rest of the side-grasp geometry because ``_target_for`` and
``_reaim_in_plane`` read it from this module's globals, so an override has to be assigned here.
"""

from __future__ import annotations

from typing import Any

import torch

from sensetwin.envs.controllers.scripted_geometry import SIDE_APPROACH_RETREAT, SIDE_GRASP_HEIGHT
from sensetwin.envs.controllers.scripted_motion import APPROACH_HEIGHT, GRASP_Z_OFFSET, LIFT_HEIGHT
from sensetwin.envs.controllers.scripted_phases import _Phase
from sensetwin.robots.kinematics import quat_to_matrix


SIDE_TOOL_REACH: float = 0.042
"""How far the tool point is retracted from the cup's axis for a side grasp [m].

The pads extend from the finger origins along the approach, so the origins can sit this far out with the pads still
spanning the cup. **That argument is about the pads, and the number is not set by the pads — it is set by the palm**,
which is 8 mm *ahead* of the origins and 200 mm wide across them. Measured from the reference Franka's collision
geometry at the pose a side approach actually reaches::

    body              along the approach, relative to the tool point
    finger pads       -54 mm .. 0        (forward is towards the cup)
    palm              -8 mm .. +84 mm

So at a retraction of ``r`` the palm's leading face stands ``r - 8 mm`` from the cup's axis, and any part of it inside
the cup's radius at that height is a collision. The cup's radius at the 70 mm this task grasps at is **30.59 mm**, so
the retraction has to exceed **38.6 mm** — and this constant used to be **0.030**, i.e. the hand started 8.6 mm inside
the cup. The palm's own sensor is what showed it: **1450 N** on the palm with the jaws at [237, 118] N and one of them
at zero, which reads as a failed close on a jaw-only sensor.

The upper end of the window is the pads' 54 mm of forward reach: a pad is a plane at ``x = w`` meeting a circle of
radius ``r`` at ``y = +-sqrt(r^2 - w^2)``, and the contact band across the pad's 21 mm of height reaches ``y = +-10 mm``
at its top, so both of those have to lie inside the pad's span. Swept in the simulator, **layout-matched** (the
deterministic play layout, so a difference between two points is this number and not a different set of cups)::

    height   retraction   palm contact   peak     median lift
    70 mm      42 mm        3/6          383 N      20.4 mm
    70 mm      46 mm        0/6            0 N      55.8 mm
    45 mm      42 mm        1/8          302 N      94.4 mm

and the two are set together: this constant belongs to the height the task grasps at
(:data:`tasks.move_cup.assets.REFERENCE_CUP_SIDE_GRASP_HEIGHT`, **45 mm**), whose own docstring derives the band of
usable heights and measures the sweep. At 45 mm the window the two constraints leave is ``[39.2, 43.7] mm`` and this
sits inside it; at 70 mm it is ``[42, 42.6]`` — which is why the height moved rather than the reach alone.
"""


def close_centering_world(
    bias: torch.Tensor,
    hand_rotation: torch.Tensor,
    jaw_axis: int,
    sign: int,
) -> torch.Tensor:
    """Maps a signed close bias along the realized left-to-right jaw axis.

    Args:
        bias: ``(num_envs,)`` signed jaw-axis reference offset [m].
        hand_rotation: ``(num_envs, 3, 3)`` realized world hand rotations.
        jaw_axis: Hand-local axis separating the jaws [-].
        sign: Gripper jaw-axis convention: Panda −1, Robotiq +1 [-].

    Returns:
        ``(num_envs, 3)`` world correction [m] along that offset.
    """
    return sign * bias[:, None] * hand_rotation[:, :, jaw_axis]


class _TargetsMixin:
    # ------------------------------------------------------------------ geometry

    def _object_positions(self, env: Any, attribute: str) -> torch.Tensor:
        """Returns one live position per environment, selected by a slot array.

        Args:
            env: The environment.
            attribute: ``"target_slot"`` or ``"reference_slot"``.

        Returns:
            ``(num_envs, 3)`` world positions of the selected cups.
        """
        slots = getattr(env, attribute)
        positions = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        for slot, name in enumerate(env.object_names):
            ids = (slots == slot).nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            live = env.scene[name].data.body_link_pose_w.torch.reshape(env.num_envs, -1)
            positions[ids] = live[ids, :3]
        return positions

    def _object_rotations(self, env: Any, attribute: str) -> torch.Tensor:
        """Returns one live rotation per environment, selected by a slot array.

        The orientation half of :meth:`_object_positions`, and it exists for one caller: the closing axis a pad grasp
        aims at is the object's *own* face, which is a direction only the object's rotation can state
        (:func:`object_closing_axis`). An object this reads but never turns is the identity, and the axis that comes back
        is the world axis its face happens to lie along.

        Args:
            env: The environment.
            attribute: ``"target_slot"`` or ``"reference_slot"``.

        Returns:
            ``(num_envs, 3, 3)`` world rotations with ``R = [x | y | z]`` in columns.
        """
        slots = getattr(env, attribute)
        rotations = torch.zeros((env.num_envs, 3, 3), dtype=torch.float32, device=env.device)
        rotations[:, 0, 0] = 1.0
        rotations[:, 1, 1] = 1.0
        rotations[:, 2, 2] = 1.0
        for slot, name in enumerate(env.object_names):
            ids = (slots == slot).nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            live = env.scene[name].data.body_link_pose_w.torch.reshape(env.num_envs, -1)
            rotations[ids] = quat_to_matrix(live[ids, 3:7])
        return rotations

    def _object_axis_point(self, env: Any, attribute: str, height: float) -> torch.Tensor:
        """Returns the point on the object's **own axis** ``height`` above its origin.

        Which is *not* the origin plus ``height`` in ``z``, and the difference is the size of the grip. An asset's pose
        is its base, so for a leaning object the base centre and the axis at the pad height are different points: on the
        shipped side cycle the cup is leaned to 5.7 degrees by the time the close ends, and its axis 44 mm up sits
        **5.2 mm away in x and 4.3 mm in y** from the base centre — 6.7 mm against the **0.783 mm** press the cup's
        2.283 mm wall allows at that height. Aiming at the base therefore misplaces the pads by roughly eight presses,
        which is the difference between a squeeze and a shove.

        Args:
            env: The environment.
            attribute: ``"target_slot"`` or ``"reference_slot"``.
            height: How far up the object's own axis to step [m].

        Returns:
            ``(num_envs, 3)`` world position of that point on the axis.
        """
        slots = getattr(env, attribute)
        base = self._object_positions(env, attribute)
        axis = torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)
        axis[:, 2] = 1.0
        for slot, name in enumerate(env.object_names):
            ids = (slots == slot).nonzero(as_tuple=False).squeeze(-1)
            if ids.numel() == 0:
                continue
            live = env.scene[name].data.body_link_pose_w.torch.reshape(env.num_envs, -1)
            qx, qy, qz, qw = (live[ids, 3 + i] for i in range(4))
            axis[ids, 0] = 2.0 * (qx * qz + qw * qy)
            axis[ids, 1] = 2.0 * (qy * qz - qw * qx)
            axis[ids, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
        # Step along the axis until its height rises by `height`. The clamp is the guard for an object lying on its
        # side, where the axis has no meaningful height and the caller's waypoint is meaningless anyway; it keeps the
        # step finite rather than demanding a tilt the task never produces.
        along = height / torch.clamp(axis[:, 2], min=0.2)
        return base + axis * along[:, None]

    def _target_for(self, phase: _Phase, env: Any) -> torch.Tensor:
        """Returns the tool target for a phase.

        Args:
            phase: The active phase.
            env: The environment.

        Returns:
            ``(num_envs, 3)`` desired tool position in the world [m].
        """
        cup = self._object_positions(env, "target_slot")
        reference = self._object_positions(env, "reference_slot")
        gap = float(env.cfg.goal_gap)
        # A task should declare this: the right height follows from the object's size and the gripper's geometry, not
        # from tuning. The constant is only a fallback for an environment that declares nothing.
        z_offset = float(getattr(env.cfg, "grasp_z_offset", GRASP_Z_OFFSET))
        # The goal is where the **placed object's origin** belongs, and that is not always the reference object's own
        # height. A task whose goal is a *raised surface* — a plate the object is set down **on** — states the
        # difference here, and the difference is the whole placement: driven to the plate's own origin the object's
        # origin lands half a plate thickness into the plate, and the object is squeezed out sideways instead of set
        # down. `0.0` is a goal at the reference's own height on the same surface, which is what a "place it beside"
        # task leaves it at; both tasks state it in their config, and both are the same three lines of arithmetic.
        place_lift = float(getattr(env.cfg, "place_z_offset", 0.0))
        goal = torch.stack(
            [reference[:, 0], reference[:, 1] + env.side_sign * gap, reference[:, 2] + place_lift], dim=-1
        )
        up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=env.device)

        if self._approach == "top":
            # `grasp_z_offset` is the *tool's* height above the object, and that is the whole story for a top-down
            # grasp: the pads hang below the finger origins, so the tool sits high and the grip happens lower down. It
            # is also the height the object's **origin** ends up below the tool, which is why the goal waypoints use the
            # same number and the release lands the object on the goal — for a wedged object and a hanging one alike.
            # Separating the two was tried and measured at 0/12 against 4/8; see `MoveCupCfg.grasp_z_offset`.
            grasp_cup, above_cup = cup + up * z_offset, cup + up * max(APPROACH_HEIGHT, z_offset + .05)
            grasp_goal, above_goal = goal + up * z_offset, goal + up * max(APPROACH_HEIGHT, z_offset + .05)
        else:
            # A side grasp separates the two roles `grasp_z_offset` conflates: the *height* the pads close at, and how
            # far the tool is *retracted* along the approach. Going in horizontally, the tool sits at the grip height
            # and reaches in from the side, and the pre-grasp waypoint is further back along the same line.
            assert self._approach_axis is not None
            retract = -self._approach_axis
            # The height comes from the *task*, like `grasp_z_offset` does, because the commanded grip width is derived
            # from the radius the pads close around — so where the grasp happens is what sets the grip, and the two
            # cannot be allowed to disagree. The module constant is only a fallback for an environment that declares
            # nothing.
            side_height = float(getattr(env.cfg, "side_grasp_height", SIDE_GRASP_HEIGHT))

            def side_point(anchor: torch.Tensor, along: float, height: float) -> torch.Tensor:
                """Returns a point ``along`` metres back along the approach and ``height`` above the anchor."""
                return anchor + retract * along + up * height

            # At zero pitch the pre-grasp waypoint is level with the grasp.
            # A task may pitch the entire approach when table clearance needs it;
            # both waypoints and the hand orientation then share that same axis.
            # Rotate clear of the cup in `orient` before advancing; rotating
            # during the final approach sweeps the long fingertips into its rim.
            # The grasp waypoints are anchored on the object's **axis at the pad height**, not on its base pose, because
            # an asset's pose *is* its base: see `_cup_axis_point`. The placing waypoints keep the base-derived goal,
            # because that is the point the task's own predicate scores the object against.
            cup_axis = self._object_axis_point(env, "target_slot", side_height)
            grasp_cup = side_point(cup_axis, SIDE_TOOL_REACH, 0.0)
            above_cup = side_point(cup_axis, SIDE_TOOL_REACH + SIDE_APPROACH_RETREAT, 0.0)
            grasp_goal = side_point(goal, SIDE_TOOL_REACH, side_height)
            above_goal = side_point(goal, SIDE_TOOL_REACH + SIDE_APPROACH_RETREAT, side_height)

        # A lift raises the point the grasp was made from. Building it as ``object + up * LIFT_HEIGHT`` instead is the
        # whole of :data:`LIFT_HEIGHT`'s cautionary note: for a side grasp it silently turns a vertical lift into a
        # 42 mm slide along the approach axis, with the pads closed, *and* overshoots the grip's own height.
        lift_cup, lift_goal = grasp_cup + up * LIFT_HEIGHT, grasp_goal + up * LIFT_HEIGHT

        if phase.target == "current":
            # Hold station: the tool's target is where it already is, so the *only* task with a non-zero error is the
            # orientation one. This is what an ``orient`` phase is for — see `PHASES`.
            if self._phase_start is None:
                raise RuntimeError("the 'current' target needs a phase start position")
            return self._phase_start.clone()
        if phase.target == "cup_above":
            return above_cup
        if phase.target == "cup_grasp":
            return grasp_cup
        if phase.target == "cup_lifted":
            return lift_cup
        if phase.target == "goal_lifted":
            return lift_goal
        if phase.target == "goal_grasp":
            return grasp_goal
        if phase.target == "goal_above":
            return above_goal
        if phase.target == "hold":
            if self._hold_target is None:
                raise RuntimeError(f"phase {phase.name!r} has no previous target to hold")
            return self._hold_target
        raise ValueError(f"unknown phase target {phase.target!r}")

    def _reaim_in_plane(self, phase: _Phase, env: Any) -> torch.Tensor:
        """Recomputes a live phase's target from the object's current pose, holding the frozen components.

        Which components those are depends on the approach — see :data:`APPROACH_FROZEN_AXES`, which is also where the
        cost of chasing one that should be frozen is measured.

        Args:
            phase: The live phase being re-aimed.
            env: The environment.

        Returns:
            ``(num_envs, 3)`` desired tool position in the world [m], with the frozen components from phase entry.
        """
        live = self._target_for(phase, env)
        assert self._phase_frozen is not None, "a live phase must have entered through _enter_phase"
        out = live.clone()
        out[:, list(self._frozen_axes)] = self._phase_frozen
        return out

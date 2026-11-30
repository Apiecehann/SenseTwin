"""The "put the cube on the plate" success predicate — the reference implementation.

Pure module: no simulator, no tensors. This is the *specification* of success for
``OSL-CubePlate-Franka-Warp-v0``; the warp kernel in :mod:`tasks.mdp.terminations` implements the same predicate on
device, and the parity test asserts the two agree.

The task is one cube and one plate: the cube spawns at the centre of the table, the plate on the **left** (``+y``) or
the **right** (``-y``), drawn per episode, and success is that the cube has been picked up and put **on the plate**.

Three of the conditions are the same statement move-cup makes — upright, released, at rest — because they are about the
object rather than about the goal. What is different is the goal itself, and it is different in kind: "beside the
reference cup" is a *relative* placement (a lateral gap on a commanded side, aligned in ``x``), while "on the plate" is
**containment in a region** — the plate's own footprint. That is why the predicate here is
:attr:`~tasks.spec.SuccessSpec.kind`'s reserved ``place_absolute`` rather than ``move_relative``:

===================================  ====================================================
Condition                            Measurement
===================================  ====================================================
inside the plate's footprint         ``|target.xy - reference.xy| <= inside_radius``
resting on the plate's top surface   ``|(target.z - half_height) - plate_top| <= margin``
upright                              ``dot(object_up, world_up) > upright_threshold``
released                             ``gripper_open_ratio >= gripper_open_ratio``
at rest                              ``|target velocity| <= max_object_speed``
===================================  ====================================================

**Why the height test is two-sided and how tight it has to be.** The plate is a disc of a known thickness standing on
the table, so "on the plate" and "on the table beside the plate" differ in the object's *height* by exactly that
thickness — and nothing else distinguishes them: the cube would be upright, released and at rest in both cases, and on a
1.2 m table it could rest a centimetre outside the plate's rim. The tolerance therefore has to be **smaller than the
plate's own thickness**, or a cube left on the table counts as placed; :data:`~tasks.cube_plate.assets.PLATE_THICKNESS`
is 8 mm and the shipped margin is half of it. The test is two-sided rather than "at or above" because a cube pushed
*into* the plate is a penetration the solver should not be producing, and one that reached the margin is worth failing
rather than reporting as a placement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from sensetwin.envs.spec import SuccessSpec
from sensetwin.envs.interfaces import TaskState, up_z_from_quat

__all__ = ["PlaceCheck", "place_on_plate_success", "plate_goal_position"]


@dataclass(frozen=True, slots=True)
class PlaceCheck:
    """Every condition of a placement judgement, plus the measurement behind it.

    The counterpart of :class:`~tasks.interfaces.SuccessCheck` for a ``place_absolute`` success: the same shape of record
    (every condition, its measurement, a verdict and the names of the conditions that failed) for a predicate whose
    conditions are containment rather than a lateral relation. Kept as its own record rather than as extra fields on
    ``SuccessCheck`` because the two disagree about what the conditions *are*: a reader of a run's evaluation output
    should not have to check which kind it was reading to know whether ``x_error`` meant anything.

    Attributes:
        inside_ok: The object's centre is within the plate's usable footprint.
        centre_error: Horizontal distance from the object's centre to the plate's axis [m].
        on_plate_ok: The object rests on the plate's top surface rather than on the table.
        bottom_error: ``|object bottom - plate top surface|`` [m].
        upright_ok: The object is upright.
        upright_score: ``dot(object_up, world_up)`` [1].
        gripper_open_ok: The object has been released.
        gripper_open_ratio: Measured gripper opening in ``[0, 1]``.
        stable_ok: The object is slow enough to count as settled.
        speed: Object linear speed [m/s].
    """

    inside_ok: bool
    centre_error: float
    on_plate_ok: bool
    bottom_error: float
    upright_ok: bool
    upright_score: float
    gripper_open_ok: bool
    gripper_open_ratio: float
    stable_ok: bool
    speed: float

    @property
    def success(self) -> bool:
        """Whether every condition holds."""
        return (
            self.inside_ok
            and self.on_plate_ok
            and self.upright_ok
            and self.gripper_open_ok
            and self.stable_ok
        )

    def failed_conditions(self) -> tuple[str, ...]:
        """Returns the names of the conditions that did not hold."""
        pairs = (
            ("inside", self.inside_ok),
            ("on_plate", self.on_plate_ok),
            ("upright", self.upright_ok),
            ("gripper_open", self.gripper_open_ok),
            ("stable", self.stable_ok),
        )
        return tuple(name for name, ok in pairs if not ok)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "cube_inside_ok": self.inside_ok,
            "cube_centre_error": self.centre_error,
            "cube_on_plate_ok": self.on_plate_ok,
            "cube_bottom_height_error": self.bottom_error,
            "cube_upright_ok": self.upright_ok,
            "success_cube_upright_score": self.upright_score,
            "gripper_open_ok": self.gripper_open_ok,
            "gripper_open_percentage": self.gripper_open_ratio,
            "stable_ok": self.stable_ok,
            "cube_speed": self.speed,
            "success": self.success,
            "failed_conditions": list(self.failed_conditions()),
        }


def place_on_plate_success(
    spec: SuccessSpec,
    state: TaskState,
    *,
    inside_radius: float,
    plate_top: float,
    object_half_height: float,
) -> PlaceCheck:
    """Judges one environment of the cube-in-plate task.

    Args:
        spec: Success thresholds. ``goal_region`` is not read here — the caller states the region's radius as
            *inside_radius*, because the radius is ``plate - object`` and only the caller knows both — but
            ``height_margin``, ``upright_threshold``, ``gripper_open_ratio``, ``max_object_speed`` and
            ``require_release`` are.
        state: Geometric state of the environment, with ``reference_pos`` at the **plate's own origin**.
        inside_radius: How far the object's centre may be from the plate's axis [m].
        plate_top: Height of the plate's top surface above the plate's own origin [m].
        object_half_height: Half the object's height, i.e. how far its bottom is below its origin [m].

    Returns:
        The check record, including every measurement behind the verdict.
    """
    target_x, target_y, target_z = state.target_pos
    reference_x, reference_y, reference_z = state.reference_pos

    centre_error = math.hypot(target_x - reference_x, target_y - reference_y)
    inside_ok = centre_error <= inside_radius

    bottom = target_z - object_half_height
    bottom_error = abs(bottom - (reference_z + plate_top))
    on_plate_ok = bottom_error <= spec.height_margin

    upright_score = up_z_from_quat(state.target_quat)
    upright_ok = upright_score > spec.upright_threshold

    gripper_open_ratio = float(state.gripper_open_ratio)
    gripper_open_ok = gripper_open_ratio >= spec.gripper_open_ratio if spec.require_release else True

    vel_x, vel_y, vel_z = state.target_lin_vel
    speed = math.sqrt(vel_x * vel_x + vel_y * vel_y + vel_z * vel_z)
    stable_ok = speed <= spec.max_object_speed

    return PlaceCheck(
        inside_ok=inside_ok,
        centre_error=centre_error,
        on_plate_ok=on_plate_ok,
        bottom_error=bottom_error,
        upright_ok=upright_ok,
        upright_score=upright_score,
        gripper_open_ok=gripper_open_ok,
        gripper_open_ratio=gripper_open_ratio,
        stable_ok=stable_ok,
        speed=speed,
    )


def plate_goal_position(
    plate_pos: Sequence[float],
    side_sign: float,
    lateral_offset: float,
    height_offset: float,
) -> tuple[float, float, float]:
    """Returns the point the object's **origin** should occupy when it is on the plate.

    The pure twin of the goal the kernel and the controller both build: the plate's axis, offset laterally by
    ``side_sign * lateral_offset`` and raised by ``height_offset``. ``lateral_offset`` is ``0`` for this task — the goal
    *is* the plate's centre — and exists because the offset is what a "beside it on the commanded side" task is made of,
    so the two tasks' goal points are one function with one argument apart.

    Args:
        plate_pos: The plate's origin in the world [m].
        side_sign: ``+1`` for the plate on ``+y``, ``-1`` on ``-y`` [-].
        lateral_offset: Lateral distance from the plate's axis [m].
        height_offset: How far above the plate's origin the object's origin belongs [m].

    Returns:
        The goal position in the world [m].
    """
    return (
        float(plate_pos[0]),
        float(plate_pos[1]) + float(side_sign) * float(lateral_offset),
        float(plate_pos[2]) + float(height_offset),
    )

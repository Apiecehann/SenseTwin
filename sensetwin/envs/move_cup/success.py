"""The "move cup" success predicate — the reference implementation.

Pure module: no simulator, no tensors. This is the *specification* of success for
``OSL-MoveCup-Franka-Warp-v0``; the warp kernel in :mod:`tasks.mdp.terminations` implements the same predicate on
device, and the parity test asserts the two agree.

The conditions and their defaults are ported field-for-field from the scripted ViTaForge reference task
(``envs/move_cup.py::check_success``):

===========================  ==========================================  ===================================
Condition                    Reference constant                            Our field
===========================  ==========================================  ===================================
on the table                 ``SUCCESS_TABLE_HEIGHT_TOLERANCE = 0.010``  ``table_height_tolerance``
upright                      ``SUCCESS_UPRIGHT_SCORE_THRESHOLD = 0.95``  ``upright_threshold``
on the requested side        ``signed_y_gap > 0``                        ``min_side_gap`` (see below)
aligned with the reference   ``SUCCESS_MAX_X_ERROR = 0.030``             ``x_tolerance``
released                     ``SUCCESS_GRIPPER_OPEN_RATIO = 0.90``       ``gripper_open_ratio``
===========================  ==========================================  ===================================

**One deliberate deviation:** the reference accepts *any* strictly positive lateral gap, because a scripted
trajectory guarantees a real move by construction. A trained policy would exploit that and "succeed" by nudging the
cup a millimetre sideways, so :attr:`SuccessSpec.min_side_gap` defaults to ``0.05`` m. Set it to ``0.0`` to
reproduce the reference semantics exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from sensetwin.envs.spec import SuccessSpec
from sensetwin.envs.interfaces import SuccessCheck, TaskState, up_z_from_quat

__all__ = ["SuccessHoldState", "apply_success_hold", "move_cup_success"]


@dataclass(frozen=True, slots=True)
class SuccessHoldState:
    """Per-environment success hold counters, mirroring the device-side state.

    Attributes:
        hold_counter: Consecutive steps the predicate has held [-].
        first_success_step: Step index at which success latched, or ``-1``.
    """

    hold_counter: int = 0
    first_success_step: int = -1


def move_cup_success(spec: SuccessSpec, state: TaskState, side_sign: float) -> SuccessCheck:
    """Judges one environment of the move-cup task.

    Args:
        spec: Success thresholds.
        state: Geometric state of the environment.
        side_sign: ``+1`` to place on the ``+y`` side of the reference cup, ``-1`` for ``-y``.

    Returns:
        The check record, including every measurement behind the verdict.
    """
    target_x, target_y, target_z = state.target_pos
    reference_x, reference_y, reference_z = state.reference_pos

    table_height_error = abs(target_z - reference_z)
    on_table_ok = table_height_error <= spec.table_height_tolerance

    upright_score = up_z_from_quat(state.target_quat)
    upright_ok = upright_score > spec.upright_threshold

    side_gap = side_sign * (target_y - reference_y)
    on_selected_side_ok = side_gap > spec.min_side_gap

    x_error = abs(target_x - reference_x)
    x_ok = x_error <= spec.x_tolerance

    gripper_open_ratio = float(state.gripper_open_ratio)
    gripper_open_ok = gripper_open_ratio >= spec.gripper_open_ratio if spec.require_release else True

    vel_x, vel_y, vel_z = state.target_lin_vel
    speed = math.sqrt(vel_x * vel_x + vel_y * vel_y + vel_z * vel_z)
    stable_ok = speed <= spec.max_object_speed

    return SuccessCheck(
        on_table_ok=on_table_ok,
        table_height_error=table_height_error,
        upright_ok=upright_ok,
        upright_score=upright_score,
        on_selected_side_ok=on_selected_side_ok,
        side_gap=side_gap,
        x_ok=x_ok,
        x_error=x_error,
        gripper_open_ok=gripper_open_ok,
        gripper_open_ratio=gripper_open_ratio,
        stable_ok=stable_ok,
        speed=speed,
    )


def apply_success_hold(
    state: SuccessHoldState, *, predicate_true: bool, hold_steps: int, current_step: int
) -> SuccessHoldState:
    """Advances the per-environment success hold state machine.

    Mirrors the two device counters the kernel keeps (``hold_counter_wp`` and ``first_success_step_wp``): success
    latches the first time the predicate has held continuously for :attr:`SuccessSpec.hold_s`, and stays latched for
    the rest of the episode.

    Args:
        state: Current counter state.
        predicate_true: Whether the instantaneous predicate holds at this step.
        hold_steps: How many consecutive steps the predicate must hold to latch.
        current_step: Current step index within the episode.

    Returns:
        The updated state.
    """
    if state.first_success_step >= 0:
        return state
    if not predicate_true:
        return SuccessHoldState(hold_counter=0, first_success_step=-1)
    counter = state.hold_counter + 1
    if counter >= max(1, hold_steps):
        return SuccessHoldState(hold_counter=counter, first_success_step=current_step)
    return SuccessHoldState(hold_counter=counter, first_success_step=-1)


def goal_position(
    reference_pos: Sequence[float],
    side_sign: float,
    gap: float,
) -> tuple[float, float, float]:
    """Returns the goal point beside the reference cup.

    This is the pure twin of the goal the kernel writes into :func:`tasks.mdp.observations.goal_pos_in_base`: the
    reference cup's position shifted laterally by ``side_sign * gap`` at the reference cup's height. Keeping the two
    in one place is what lets a test assert they agree.

    Args:
        reference_pos: Reference cup position in the world [m].
        side_sign: ``+1`` for ``+y``, ``-1`` for ``-y`` [-].
        gap: Lateral distance from the reference cup [m].

    Returns:
        The goal position in the world [m].
    """
    return (
        float(reference_pos[0]),
        float(reference_pos[1]) + float(side_sign) * float(gap),
        float(reference_pos[2]),
    )

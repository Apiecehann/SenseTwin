"""Pure per-jaw contact hysteresis and fail-closed grip safety checks.

These functions do not read an environment or mutate controller state. They
classify force samples and advance independent contact latches; the gripper
update owns the resulting state transitions and immediate jaw opening.
"""

from __future__ import annotations

import torch


GRIPPER_CONTACT_FORCE: float = 1.0
"""Jaw force that counts as touching the object [N].

Measured on this scene: 0.0 N with the jaws in mid-air, 0.07-0.65 N brushing,
and 77-102 N when pressing. Anything at or above this is contact and switches
the ramp to :data:`GRIPPER_PRESS_STEP`.
"""


GRIPPER_CONTACT_EXIT_FORCE: float = 0.5
"""Force below which a contacting jaw releases its contact latch [N]."""


GRIPPER_GRASP_STEPS: int = 3
"""Consecutive control steps both jaws must hold the criterion's force [-].

Sustained rather than instantaneous, because the contact sensor alternates
between zero and hundreds of newtons within a few steps. A single-step
threshold latches on a spike rather than establishing a grip.
"""


GRIPPER_CONTACT_LIMIT_STEPS: int = 3
"""Consecutive per-jaw over-ceiling steps required for a safety trip [-].

Contact samples chatter, so a single spike must not open an otherwise stable
grip. Invalid samples and actual-effort violations remain immediate.
"""


GRIP_FAILURE_NONE: int = 0
GRIP_FAILURE_INVALID: int = 1
GRIP_FAILURE_CONTACT: int = 2
GRIP_FAILURE_EFFORT: int = 3
"""Stable reason codes stored by a failed bare-finger close."""


def contact_hysteresis_step(
    contact_force: torch.Tensor,
    entered: torch.Tensor,
    contact_steps: torch.Tensor,
    *,
    enter_force: float = GRIPPER_CONTACT_FORCE,
    exit_force: float = GRIPPER_CONTACT_EXIT_FORCE,
    stable_steps: int = GRIPPER_GRASP_STEPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advances independent per-jaw contact latches without mutating inputs.

    A jaw enters above ``enter_force`` and releases below ``exit_force``.
    The returned count is consecutive steps spent in the entered state;
    non-finite measurements release the latch and reset the count.
    """
    if not 0.0 <= exit_force < enter_force:
        raise ValueError("contact hysteresis requires 0 <= exit < enter")
    if stable_steps < 1:
        raise ValueError("stable_steps must be positive")
    finite = torch.isfinite(contact_force)
    above = finite & (contact_force >= enter_force)
    below = finite & (contact_force <= exit_force)
    next_entered = torch.where(below, False, torch.where(above, True, entered))
    holding = finite & next_entered
    next_steps = torch.where(
        holding, contact_steps + 1, torch.zeros_like(contact_steps)
    )
    return next_entered, next_steps


def _shared_contact_limit(
    limit: torch.Tensor, driven: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    active_limit = torch.where(driven, limit, 0.0)
    fallback = active_limit.max(dim=-1, keepdim=True).values
    limit = torch.where(driven, limit, fallback)
    invalid = ~(torch.isfinite(limit) & (limit > 0.0)).all()
    return limit, invalid


def _contact_ceiling_check(
    contact_force: torch.Tensor,
    effort: torch.Tensor,
    configured: float | torch.Tensor | None,
    fallback: torch.Tensor | None,
    driven: torch.Tensor,
    finite: torch.Tensor,
    invalid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checks the contact ceiling, sharing driven-jaw limits when needed."""
    limit = _contact_limit(configured, fallback)
    if limit is None:
        return torch.zeros_like(contact_force, dtype=torch.bool), invalid
    limit = torch.as_tensor(
        limit, dtype=contact_force.dtype, device=contact_force.device
    )
    if limit.ndim and limit.shape == effort.shape:
        limit, shared_invalid = _shared_contact_limit(limit, driven)
        invalid = invalid | shared_invalid
    else:
        invalid = invalid | ~torch.isfinite(limit).all() | (limit <= 0).any()
    over_contact = finite.unsqueeze(-1) & (contact_force > limit)
    return over_contact, invalid


def _contact_limit(
    configured: float | torch.Tensor | None,
    fallback: torch.Tensor | None,
) -> float | torch.Tensor | None:
    return fallback if configured is None else configured


def _contact_fallback(
    effort_limit: torch.Tensor | None, enabled: bool
) -> torch.Tensor | None:
    """Returns the effort-derived contact ceiling only when supported."""
    return effort_limit if enabled else None


def _effort_ceiling_check(
    effort: torch.Tensor,
    effort_limit: torch.Tensor | None,
    driven: torch.Tensor,
    finite: torch.Tensor,
    invalid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checks actual effort only on driven jaws and ignores passive limits."""
    if effort_limit is None:
        return torch.zeros_like(finite), invalid
    limit = torch.as_tensor(
        effort_limit, dtype=effort.dtype, device=effort.device
    )
    valid_limit = torch.isfinite(limit) & (limit > 0.0)
    invalid = invalid | (~valid_limit & driven).any()
    over_effort = finite & ((effort > limit) & driven).any(-1)
    return over_effort, invalid


def _advance_contact_limit(
    over_contact: torch.Tensor, contact_over_steps: torch.Tensor
) -> torch.Tensor:
    """Counts consecutive contact-limit violations and resets on safe steps."""
    return torch.where(
        over_contact,
        contact_over_steps + 1,
        torch.zeros_like(contact_over_steps),
    )


def _failure_reason(
    invalid: torch.Tensor, over_contact: torch.Tensor
) -> torch.Tensor:
    """Selects the stable reason code for invalid, contact, or effort trips."""
    return torch.where(
        invalid,
        GRIP_FAILURE_INVALID,
        torch.where(over_contact, GRIP_FAILURE_CONTACT, GRIP_FAILURE_EFFORT),
    )


def grip_safety_trip(
    contact_force: torch.Tensor,
    effort: torch.Tensor,
    effort_limit: torch.Tensor | None,
    contact_force_max: float | torch.Tensor | None,
    contact_over_steps: torch.Tensor,
    *,
    load: torch.Tensor | None = None,
    driven: torch.Tensor | None = None,
    contact_effort_fallback: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns a per-environment trip mask and stable failure reason.

    Non-finite contact, spring-load, or effort samples and non-finite or
    non-positive published limits fail closed. Contact and actual-effort
    ceilings are checked independently. A jaw's contact violation trips after
    :data:`GRIPPER_CONTACT_LIMIT_STEPS` consecutive steps; a safe step resets
    that jaw's count. Invalid samples and effort violations trip immediately.
    ``None`` uses the hardware effort ceiling for contact only when
    ``contact_effort_fallback`` is true. An absent ceiling disables only the
    comparison.
    """
    finite = (
        torch.isfinite(contact_force).all(-1)
        & torch.isfinite(effort).all(-1)
    )
    if load is not None:
        finite = finite & torch.isfinite(load).all(-1)
    invalid = ~finite
    if driven is None:
        driven = torch.ones_like(effort, dtype=torch.bool)
    fallback = _contact_fallback(effort_limit, contact_effort_fallback)
    over_contact, invalid = _contact_ceiling_check(
        contact_force,
        effort,
        contact_force_max,
        fallback,
        driven,
        finite,
        invalid,
    )
    contact_over_steps = _advance_contact_limit(
        over_contact, contact_over_steps
    )
    contact_limit_reached = over_contact & (
        contact_over_steps >= GRIPPER_CONTACT_LIMIT_STEPS
    )
    over_effort, invalid = _effort_ceiling_check(
        effort, effort_limit, driven, finite, invalid
    )
    trip = invalid | contact_limit_reached.any(-1) | over_effort
    reason = torch.where(
        trip,
        _failure_reason(invalid, contact_limit_reached.any(-1)),
        GRIP_FAILURE_NONE,
    )
    return trip, reason, contact_over_steps

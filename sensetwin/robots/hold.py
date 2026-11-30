"""The pose a position-servo arm actually holds, and how to find it.

An ``ImplicitActuator`` is a **spring**. It has no model of the arm's weight, so a joint does not settle where it was
told to be: it settles where its spring force balances the load. On this plant that is not a detail — measured with
upstream's own Franka gains (80 N·m/rad, 4 N·m·s/rad), the arm rests **0.220 rad** below its command, which is
**152 mm** at the tool, and the underdamped servo takes more than two seconds to get there.

That matters at *reset* time, when the scene is written rather than commanded. A reset puts the arm in the pose the
task names (a grasp-ready pose it can reach down from) and the plant then drops it, so every episode opens with the
hand falling 152 mm and ringing. Writing the joints at the pose the servo *holds* removes the fall without touching
the physics: the same weight, the same gains, the same command — the arm simply starts where it was going to end up
anyway.

Measured, by letting the arm settle from its reset pose with a zero command::

    step   max|q - command|   tool z [m]
       0            0.0872        0.4276     <- the reset pose
       9            0.2310        0.2860     <- first turning point, 0.055 rad short of the rest pose
      24            0.2235        0.3204
      57            0.2219        0.3095     <- still ringing, and 0.020 rad from settled over 30 steps
     138            0.2205        ...        <- what it takes to hold a whole window to 1 mrad

The **window** is the part worth keeping: an underdamped servo passes through zero velocity twice per swing, so a
velocity test stops on the first turning point with the arm still 24 mm from where it will end up. Comparing the pose
with where it was a full swing ago cannot be fooled that way.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

__all__ = [
    "HOLD_SETTLE_STEPS",
    "HOLD_TOLERANCE",
    "HOLD_WINDOW_STEPS",
    "settle_pose",
]

HOLD_WINDOW_STEPS: int = 30
"""Control steps over which the pose must stop changing to count as settled [-].

One period of the arm's own swing at these gains. Measured: the tool's height oscillates with a period of about 27
control steps, so a window shorter than that cannot tell "arrived" from "passing through".
"""

HOLD_TOLERANCE: float = 1.0e-3
"""Largest joint change over :data:`HOLD_WINDOW_STEPS` that counts as settled [rad].

1 mrad is about 0.4 mm at the tool on this arm. The physical arm's ring decays slowly enough that it does not reach
this in any useful number of steps, which is why the budget below is the limit that actually binds.
"""

HOLD_SETTLE_STEPS: int = 180
"""Steps to settle for before using the pose anyway [-].

Six seconds of simulated time. Measured on the physical arm, the residual motion over a window at this point is what
:func:`settle_pose` returns as ``deviation``; the scripted (gravity-compensated) arm is already still and returns after
one window.
"""


def settle_pose(
    sample_pose: Callable[[], torch.Tensor],
    advance: Callable[[], Any],
    *,
    window: int = HOLD_WINDOW_STEPS,
    tolerance: float = HOLD_TOLERANCE,
    max_steps: int = HOLD_SETTLE_STEPS,
) -> tuple[torch.Tensor, int, float]:
    """Advances a plant until its pose stops changing, and returns the pose it settles on.

    Args:
        sample_pose: Returns the pose being watched, as a 1-D tensor of joint positions.
        advance: Advances the plant by one control step.
        window: Steps over which the pose must hold still [-].
        tolerance: Change over *window* below which the plant counts as settled [rad].
        max_steps: Step budget [-]; the pose measured at the end is returned when it runs out.

    Returns:
        ``(pose, steps, deviation)`` — the pose it settled on, how many :paramref:`advance` calls that took, and the
        largest change over the last *window* steps at that point. ``deviation`` is ``inf`` when the budget was too
        short to fill a window, since nothing was measured.

    Example:
        A ringing plant is stepped until a whole window of poses agrees::

            pose, steps, deviation = settle_pose(lambda: robot_pos(), lambda: env.step(action))
    """
    history: list[torch.Tensor] = []
    deviation = float("inf")
    steps = 0
    while True:
        pose = sample_pose()
        history.append(pose.detach().clone())
        if len(history) > window:
            history.pop(0)
        if len(history) == window:
            deviation = max(float((pose - past).abs().max()) for past in history)
            if deviation <= tolerance:
                return pose.detach().clone(), steps, deviation
        if steps >= max_steps:
            return history[-1], steps, deviation
        advance()
        steps += 1

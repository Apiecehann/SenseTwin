"""Motion planning — Module 04's H3.

:class:`CuRoboPlanner` adapts the vendored cuRobo to two questions: *where is the tool?* (forward kinematics) and
*which joint configuration puts it here, if any?* (inverse kinematics). It is the replacement for hand-rolled joint
waypoints, and the reason ``control.scripted`` can be expected to become a scripted *manipulation* tier.

It is not a per-step controller. A solve costs 7.6 ms against an 8.3 ms control period, so the damped-least-squares
servo in :mod:`hardware.kinematics` still drives each tick; the planner supplies the waypoints.
"""

from __future__ import annotations

from hardware.planning.curobo_planner import (
    CUROBO_ROBOT,
    CUROBO_TOOL_FRAME,
    DEFAULT_NUM_SEEDS,
    ORIENTATION_TOLERANCE,
    POSITION_TOLERANCE,
    CuRoboPlanner,
    IkSolution,
    LinkPose,
)

__all__ = [
    "CUROBO_ROBOT",
    "CUROBO_TOOL_FRAME",
    "DEFAULT_NUM_SEEDS",
    "ORIENTATION_TOLERANCE",
    "POSITION_TOLERANCE",
    "CuRoboPlanner",
    "IkSolution",
    "LinkPose",
]

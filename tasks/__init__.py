"""Task contract for the OSL framework.

Public surface split by dependency weight:

* :mod:`tasks.spec` / :mod:`tasks.interfaces` / :mod:`tasks.move_cup.success` — **pure**. No simulator, no
  ``isaaclab``, no ``warp``. Importable and unit-testable on any machine.
* :mod:`tasks.cfg` / :mod:`tasks.env` / :mod:`tasks.mdp` — touch the simulator, and do so only through
  :mod:`deps` (the single seam that will become ``deps`` once Module 01 is implemented).
"""

from tasks.spec import (
    ActionSpec,
    ObservationGroup,
    ObservationKind,
    ObservationSpec,
    SuccessSpec,
    TaskSpec,
)
from tasks.interfaces import EvaluationResult, SuccessCheck, Task, TaskState

__all__ = [
    "ActionSpec",
    "EvaluationResult",
    "ObservationGroup",
    "ObservationKind",
    "ObservationSpec",
    "SuccessCheck",
    "SuccessSpec",
    "Task",
    "TaskSpec",
    "TaskState",
]

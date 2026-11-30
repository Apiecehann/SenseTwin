"""Module 08 — the runtime instance. Design: ``docs/08-runtime.md``.

Public surface, ordered by what importing it costs:

* :mod:`runtime.cfg` — :class:`InstanceCfg`, :class:`PhysicsPreset` and the requirement check. Imports :mod:`deps`
  only, and nothing from it at import time but the config mechanism, so a task config may import it.
* :mod:`runtime.trials` — :class:`TrialPlan`: which seed each trial of a run is, and when a collection has collected
  enough. Pure: the stdlib, and nothing at all at import time.
* :mod:`runtime.plan` — slots, waves and their validation. Pure: stdlib plus the task registry's *names*.
* :mod:`runtime.instance` — the runner. Builds environments through the registry, so it is imported by the tools that
  drive a real simulation and never by a config. Exposed lazily for that reason: importing :mod:`runtime` must not drag
  in ``torch``, ``warp`` or the environment layer.
"""

from __future__ import annotations

from typing import Any

from sensetwin.sim.runtime.cfg import DEFAULT_PHYSICS_PRESET, PHYSICS_PRESETS, InstanceCfg, InstanceSpecError, PhysicsPreset
from sensetwin.sim.runtime.trials import Trial, TrialError, TrialPlan

__all__ = [
    "DEFAULT_PHYSICS_PRESET",
    "PHYSICS_PRESETS",
    "InstanceCfg",
    "InstanceSpecError",
    "PhysicsPreset",
    "PlanError",
    "RunPlan",
    "SimInstance",
    "TaskSlot",
    "Trial",
    "TrialError",
    "TrialPlan",
    "Wave",
    "slot_from_spec",
]

_LAZY = ("PlanError", "RunPlan", "SimInstance", "TaskSlot", "Wave", "slot_from_spec")


def __getattr__(name: str) -> Any:
    """Resolves the runner and the plan types on first use (PEP 562).

    Args:
        name: Attribute being looked up.

    Returns:
        The resolved object.

    Raises:
        AttributeError: If the name is not part of this package's surface.
    """
    if name in _LAZY:
        import sensetwin.sim.runtime.instance as _instance
        import sensetwin.sim.runtime.plan as _plan

        value = getattr(_plan, name, None)
        if value is None:
            value = getattr(_instance, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

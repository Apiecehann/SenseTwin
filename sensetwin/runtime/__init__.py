"""Execution orchestration above tasks, sensors, robots and simulation."""

from __future__ import annotations

from typing import Any

from sensetwin.runtime.trials import Trial, TrialError, TrialPlan
from sensetwin.sim.config import (
    DEFAULT_PHYSICS_PRESET,
    PHYSICS_PRESETS,
    InstanceCfg,
    InstanceSpecError,
    PhysicsPreset,
)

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
    """Resolves plan and runner objects on first use."""
    if name in _LAZY:
        from sensetwin.runtime import instance, plan

        value = getattr(plan, name, None)
        if value is None:
            value = getattr(instance, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

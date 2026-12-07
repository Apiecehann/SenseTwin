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
    "TaskSlot",
    "Trial",
    "TrialError",
    "TrialPlan",
    "Wave",
    "slot_from_spec",
]

_LAZY = ("PlanError", "RunPlan", "TaskSlot", "Wave", "slot_from_spec")


def __getattr__(name: str) -> Any:
    """Resolves plan objects on first use."""
    if name in _LAZY:
        from sensetwin.runtime import plan

        value = getattr(plan, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

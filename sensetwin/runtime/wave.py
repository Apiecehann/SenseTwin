"""Prepare and execute one vectorized runtime wave."""

from __future__ import annotations

from typing import Any

from sensetwin.envs.registry import load_cfg
from sensetwin.learning.visualization import viewer_cfg
from sensetwin.runtime.plan import RunPlan, Wave
from sensetwin.runtime.results import WaveResult
from sensetwin.runtime.wave_runtime import (
    prepare_wave,
    run_loop,
    slot_results,
)
from sensetwin.runtime.wave_warnings import (
    controller_budget,
    horizon_warnings,
    reuse_warnings,
)
from sensetwin.sim.config import InstanceSpecError

__all__ = [
    "build_task_config",
    "controller_budget",
    "execute_wave",
    "horizon_warnings",
    "reuse_warnings",
]


def build_task_config(
    instance: Any,
    wave: Wave,
    *,
    plan: RunPlan | None = None,
) -> Any:
    """Builds and verifies a wave's task configuration."""
    cfg = load_cfg(wave.task_id)()
    # The task owns its plant. Controller choice never swaps the robot or
    # gravity model, so mixed-controller waves remain comparable.
    _apply_overrides(cfg, wave)
    instance.cfg.apply(
        cfg,
        num_envs=wave.num_envs,
        visualizer_cfg_factory=viewer_cfg,
    )
    names = (
        plan.names_for(wave)
        if plan is not None
        else RunPlan(slots=wave.slots).names_for(wave)
    )
    instance.cfg.verify(
        {name: cfg.physics_requirement for name in names},
        context=wave.task_id,
    )
    return cfg


def _apply_overrides(cfg: Any, wave: Wave) -> None:
    for slot in wave.slots:
        _apply_slot_overrides(cfg, wave, slot)


def _apply_slot_overrides(cfg: Any, wave: Wave, slot: Any) -> None:
    for name, value in slot.overrides.items():
        if not hasattr(cfg, name):
            raise InstanceSpecError(
                [
                    f"slot {slot.slot_id!r} overrides {name!r}, "
                    f"which task {wave.task_id!r} has no field for"
                ],
                context=wave.task_id,
            )
        setattr(cfg, name, value)


def execute_wave(
    instance: Any,
    wave: Wave,
    *,
    plan: RunPlan,
) -> WaveResult:
    """Builds, steps, and closes one wave."""
    cfg = build_task_config(instance, wave, plan=plan)
    names = tuple(plan.names_for(wave))
    runtime = prepare_wave(instance, wave, cfg, names)
    wall_s = run_loop(instance, runtime)
    slots = slot_results(runtime, wall_s)
    for slot in slots:
        print(f"[instance] {slot.slot_id}: {slot.summary.format_line()}")
    return WaveResult(
        index=wave.index,
        task_id=wave.task_id,
        num_envs=wave.num_envs,
        steps=runtime.steps,
        wall_s=wall_s + runtime.build_s,
        build_s=runtime.build_s,
        slots=slots,
    )

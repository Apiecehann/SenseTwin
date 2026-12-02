"""Run plans in one process, one simulation at a time."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sensetwin.envs.controllers import CONTROLLERS
from sensetwin.envs.registry import task_ids
from sensetwin.runtime import wave as wave_runtime
from sensetwin.runtime.plan import RunPlan, Wave
from sensetwin.runtime.results import InstanceRun, SlotResult, WaveResult
from sensetwin.runtime.runlog import RunDir, RunInfo
from sensetwin.sim.config import InstanceCfg

__all__ = [
    "InstanceRun",
    "SimInstance",
    "SlotResult",
    "WaveResult",
    "describe_plan",
    "load_plan",
]


class SimInstance:
    """Runs a plan in one process with one live simulation per wave."""

    def __init__(
        self,
        cfg: InstanceCfg,
        *,
        run: RunDir,
        max_steps: int = 20_000,
        print_every: int = 1,
    ) -> None:
        self.cfg = cfg
        self.run = run
        self.max_steps = int(max_steps)
        self.print_every = max(1, int(print_every))
        self._finished = 0

    def task_config(
        self,
        wave: Wave,
        *,
        plan: RunPlan | None = None,
    ) -> Any:
        """Builds the task configuration for a wave."""
        return wave_runtime.build_task_config(
            self,
            wave,
            plan=plan,
        )

    @staticmethod
    def controller_budget(controller_name: str) -> int | None:
        """Returns a controller's declared control-step budget."""
        return wave_runtime.controller_budget(controller_name)

    @staticmethod
    def horizon_warnings(
        cfg: Any,
        wave: Wave,
        names: Sequence[str],
    ) -> tuple[str, ...]:
        """Returns slots whose controller exceeds the horizon."""
        return wave_runtime.horizon_warnings(cfg, wave, names)

    @staticmethod
    def reuse_warnings(
        cfg: Any,
        wave: Wave,
        names: Sequence[str],
    ) -> tuple[str, ...]:
        """Returns slots that would reuse a controller."""
        return wave_runtime.reuse_warnings(cfg, wave, names)

    def run_plan(self, plan: RunPlan) -> InstanceRun:
        """Runs every wave of a plan in order."""
        plan.validate(known_task_ids=task_ids())
        self.run.write_json("plan.json", plan.to_dict())
        self.run.write_json("instance.json", self.cfg.as_dict())
        started = time.perf_counter()
        results = [
            self.run_wave(wave, plan=plan)
            for wave in plan.waves()
        ]
        elapsed = time.perf_counter() - started
        return InstanceRun(
            run=self.run,
            plan=plan,
            waves=tuple(results),
            wall_s=elapsed,
        )

    def run_wave(
        self,
        wave: Wave,
        *,
        plan: RunPlan,
    ) -> WaveResult:
        """Builds, drives, and closes one wave."""
        return wave_runtime.execute_wave(self, wave, plan=plan)

    @staticmethod
    def run_info(
        plan: RunPlan,
        *,
        mode: str = "collect",
        tag: str = "",
    ) -> RunInfo:
        """Returns the run identity for a plan."""
        first = plan.slots[0].task_id if plan.slots else "OSL-Plan"
        return RunInfo(
            task_id=(
                first if len(plan.waves()) == 1 else "OSL-MultiTask"
            ),
            mode=mode,
            seed=None,
            num_envs=plan.num_envs,
            tag=tag,
            extra={
                "slots": [slot.to_dict() for slot in plan.slots],
                "slot_names": list(plan.slot_ids()),
                "waves": len(plan.waves()),
                "controllers": sorted(
                    {slot.controller for slot in plan.slots}
                ),
                "known_policies": list(CONTROLLERS),
            },
        )


def describe_plan(plan: RunPlan) -> str:
    """Returns a human-readable description of a plan."""
    waves = plan.waves()
    lines = [
        f"plan: {len(plan.slots)} slot(s) in {len(waves)} wave(s), "
        f"widest {plan.num_envs} envs"
    ]
    names = plan.slot_ids()
    lookup = {
        id(slot): name
        for slot, name in zip(plan.slots, names, strict=True)
    }
    for wave in waves:
        slots = ", ".join(
            f"{lookup[id(slot)]}={slot.controller} "
            f"x{slot.num_envs} for {slot.episodes} ep"
            for slot in wave.slots
        )
        lines.append(
            f"  wave {wave.index}: {wave.task_id} "
            f"[{wave.num_envs} envs] {slots}"
        )
    return "\n".join(lines)


def load_plan(path: str) -> RunPlan:
    """Reads a plan document."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunPlan.from_dict(payload)

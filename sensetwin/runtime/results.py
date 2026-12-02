"""The result objects a run returns: one slot, one wave, and the whole plan.

They are values rather than behaviour — the runner fills them in and a tool reads them back — so they sit
beside the runner instead of inside it, which is what keeps :mod:`runtime.instance` to the loop and the plan it
drives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sensetwin.runtime.runlog import MetricsSummary, RunDir
from sensetwin.runtime.plan import RunPlan

__all__ = ["InstanceRun", "SlotResult", "WaveResult"]


@dataclass(slots=True)
class SlotResult:
    """What one slot of one wave produced.

    Attributes:
        slot_id: The slot's name.
        task_id: The task it ran.
        controller: Controller name it was driven by.
        env_range: Half-open range of the wave's environment indices it owned.
        num_envs: Environments it owned [-].
        episodes: Episodes it was asked for.
        finished: Episodes it actually finished [-].
        summary: The aggregate over those episodes.
        steps: Environment steps the wave took while this slot was still running.
        wall_s: Wall-clock seconds the slot's wave took.
    """

    slot_id: str
    task_id: str
    controller: str
    env_range: tuple[int, int]
    num_envs: int
    episodes: int
    finished: int
    summary: MetricsSummary
    steps: int
    wall_s: float

    def to_dict(self) -> dict[str, Any]:
        """Returns the result as a JSON-serializable dictionary.

        Returns:
            Field name to value, with the summary flattened in.
        """
        return {
            "slot_id": self.slot_id,
            "task_id": self.task_id,
            "controller": self.controller,
            "env_range": list(self.env_range),
            "num_envs": self.num_envs,
            "episodes": self.episodes,
            "finished": self.finished,
            "steps": self.steps,
            "wall_s": round(self.wall_s, 3),
            "complete": self.finished >= self.episodes,
            "summary": self.summary.to_json_dict(),
        }


@dataclass(slots=True)
class WaveResult:
    """What one wave produced, and what it cost.

    Attributes:
        index: The wave's position in the plan.
        task_id: The task the wave ran.
        num_envs: Environments the wave built.
        steps: Environment steps taken.
        wall_s: Wall-clock seconds, including the scene build.
        build_s: Wall-clock seconds the scene build alone took.
        slots: Per-slot results, in slot order.
    """

    index: int
    task_id: str
    num_envs: int
    steps: int
    wall_s: float
    build_s: float
    slots: tuple[SlotResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Returns the result as a JSON-serializable dictionary.

        Returns:
            Field name to value.
        """
        return {
            "index": self.index,
            "task_id": self.task_id,
            "num_envs": self.num_envs,
            "steps": self.steps,
            "wall_s": round(self.wall_s, 3),
            "build_s": round(self.build_s, 3),
            "steps_per_s": round(self.steps / self.wall_s, 2) if self.wall_s > 0 else None,
            "slots": [slot.to_dict() for slot in self.slots],
        }


@dataclass(slots=True)
class InstanceRun:
    """The outcome of a whole plan.

    Attributes:
        run: The run directory everything was written to.
        plan: The plan that was executed.
        waves: Per-wave results, in execution order.
        wall_s: Wall-clock seconds for the whole process.
    """

    run: RunDir
    plan: RunPlan
    waves: tuple[WaveResult, ...]
    wall_s: float

    @property
    def complete(self) -> bool:
        """Whether every slot finished the episodes it asked for."""
        return all(slot.finished >= slot.episodes for wave in self.waves for slot in wave.slots)

    def to_dict(self) -> dict[str, Any]:
        """Returns the outcome as a JSON-serializable dictionary.

        Returns:
            Field name to value.
        """
        return {
            "complete": self.complete,
            "wall_s": round(self.wall_s, 3),
            "num_envs": self.plan.num_envs,
            "waves": [wave.to_dict() for wave in self.waves],
        }

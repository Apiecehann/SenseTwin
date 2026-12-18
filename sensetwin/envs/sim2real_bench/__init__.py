"""SenseTwin-Bench (Sim-26): 26 manipulation tasks across Geometric (8), Tactile (8), Acoustic (5), and Omni-Modal (5) tracks."""
from __future__ import annotations

TRACK_NAMES: tuple[str, ...] = ("geometric", "tactile", "acoustic", "omni")


class _TaskRegistry(dict[str, object]):
    """Iterate the locked suite while accepting historical IDs for direct lookup."""

    def __missing__(self, key: str) -> object:
        return legacy_all_tasks()[key]


def all_tasks() -> dict[str, object]:
    from sensetwin.envs.sim2real_bench.sim26_registry import sim26_all_tasks

    return _TaskRegistry(sim26_all_tasks())


def tasks_by_track() -> dict[str, list[object]]:
    from sensetwin.envs.sim2real_bench.sim26_registry import sim26_tasks_by_track

    return sim26_tasks_by_track()


def legacy_all_tasks() -> dict[str, object]:
    """Access legacy pre-Sim26 tasks if needed for historical comparisons."""
    from sensetwin.envs.sim2real_bench.tasks_3d import get_tasks as get_3d
    from sensetwin.envs.sim2real_bench.tasks_audio import get_tasks as get_audio
    from sensetwin.envs.sim2real_bench.tasks_omni import get_tasks as get_omni
    from sensetwin.envs.sim2real_bench.tasks_tactile import get_tasks as get_tactile

    return {t.task_id: t for t in (get_3d() + get_tactile() + get_audio() + get_omni())}


__all__ = [
    "TRACK_NAMES",
    "all_tasks",
    "legacy_all_tasks",
    "benchmark_env_class",
    "tasks_by_track",
]


def benchmark_env_class() -> type:
    """Imports the native batch environment lazily."""
    from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv

    return BenchmarkEnv

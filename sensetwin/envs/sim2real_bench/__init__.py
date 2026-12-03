"""SenseTwin-Bench: 26 manipulation tasks across Geometric, Tactile, Acoustic, and Omni-Modal tracks."""
from __future__ import annotations

TRACK_NAMES: tuple[str, ...] = ("geometric", "tactile", "acoustic", "omni")


def all_tasks() -> dict[str, object]:
    from sensetwin.envs.sim2real_bench.tasks_3d import get_tasks as get_3d
    from sensetwin.envs.sim2real_bench.tasks_audio import get_tasks as get_audio
    from sensetwin.envs.sim2real_bench.tasks_omni import get_tasks as get_omni
    from sensetwin.envs.sim2real_bench.tasks_tactile import get_tasks as get_tactile

    return {t.task_id: t for t in (get_3d() + get_tactile() + get_audio() + get_omni())}


def tasks_by_track() -> dict[str, list[object]]:
    from sensetwin.envs.sim2real_bench.tasks_3d import get_tasks as get_3d
    from sensetwin.envs.sim2real_bench.tasks_audio import get_tasks as get_audio
    from sensetwin.envs.sim2real_bench.tasks_omni import get_tasks as get_omni
    from sensetwin.envs.sim2real_bench.tasks_tactile import get_tasks as get_tactile

    return {
        "geometric": list(get_3d()),
        "tactile": list(get_tactile()),
        "acoustic": list(get_audio()),
        "omni": list(get_omni()),
    }


__all__ = [
    "TRACK_NAMES",
    "all_tasks",
    "benchmark_env_class",
    "tasks_by_track",
]


def benchmark_env_class() -> type:
    """Imports the native batch environment lazily."""
    from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv

    return BenchmarkEnv

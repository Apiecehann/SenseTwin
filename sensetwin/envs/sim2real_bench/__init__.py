"""SenseTwin manipulation tasks, one active implementation per slot."""

from .catalog import TRACKS
from .sim26_registry import resolve_task, sim26_all_tasks as all_tasks, sim26_tasks_by_track as tasks_by_track

TRACK_NAMES = tuple(TRACKS)
__all__ = ["TRACK_NAMES", "all_tasks", "benchmark_env_class", "resolve_task", "tasks_by_track"]


def benchmark_env_class() -> type:
    from .benchmark_env import BenchmarkEnv

    return BenchmarkEnv

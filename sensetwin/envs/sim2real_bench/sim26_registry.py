"""Versioned Twin26 task runners. Importing the registry needs no simulator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .catalog import TRACKS, catalog_with_references


@dataclass(frozen=True)
class Task:
    code: str
    task_id: str
    track: str
    version: str
    embodiment: str
    scope: str
    mode: str

    def run(self, output: Path, *, case: int = 0, root: Path | None = None) -> dict:
        from .current import execute

        return execute(self, output, case=case, root=root)


def sim26_all_tasks() -> dict[str, Task]:
    return {
        row["task_id"]: Task(**{field: row[field] for field in Task.__annotations__})
        for row in catalog_with_references()
    }


def resolve_task(identifier: str) -> Task:
    tasks = sim26_all_tasks()
    if identifier in tasks:
        return tasks[identifier]
    for task in tasks.values():
        if task.code == identifier:
            return task
    raise KeyError(f"Unknown current Twin26 task {identifier!r}")


def sim26_tasks_by_track() -> dict[str, list[Task]]:
    result = {track: [] for track in TRACKS}
    for task in sim26_all_tasks().values():
        result[task.track].append(task)
    return result

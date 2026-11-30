"""Registration for the cube-in-plate task family.

Registration uses the same mechanism as upstream: ``gym.register`` at import time, with string entry points so that
importing this package does **not** import the simulator. A task registry that can be enumerated on a machine with no
GPU is a design requirement (Module 02, §T7) — the heavy objects are only touched by :func:`load_cfg` and
:func:`load_env`.
"""

from __future__ import annotations

import importlib
from typing import Any

import gymnasium as gym

__all__ = ["CUBE_PLATE_TASKS", "load_cfg", "load_env", "register", "task_ids"]

CUBE_PLATE_TASKS: dict[str, tuple[str, str]] = {
    "SenseTwin-CubePlate-v0": ("sensetwin.envs.cube_plate.cfg:CubePlateCfg", "sensetwin.envs.cube_plate.env:CubePlateEnv"),
    "SenseTwin-CubePlate-Play-v0": (
        "sensetwin.envs.cube_plate.cfg:CubePlatePlayCfg",
        "sensetwin.envs.cube_plate.env:CubePlateEnv",
    ),
}
"""Task id to ``(cfg entry point, env entry point)``."""


def _import(entry_point: str) -> Any:
    """Imports the object named by a ``module:attribute`` entry point.

    Args:
        entry_point: Entry point string.

    Returns:
        The referenced object.
    """
    module_name, _, attribute = entry_point.partition(":")
    return getattr(importlib.import_module(module_name), attribute)


def register() -> tuple[str, ...]:
    """Registers every task in this package.

    Returns:
        The registered task ids.
    """
    registered: list[str] = []
    for task_id, (cfg_entry, env_entry) in CUBE_PLATE_TASKS.items():
        if task_id in gym.registry:
            registered.append(task_id)
            continue
        gym.register(
            id=task_id,
            entry_point=env_entry,
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": cfg_entry},
        )
        registered.append(task_id)
    return tuple(registered)


def task_ids() -> tuple[str, ...]:
    """Returns the task ids provided by this package.

    Returns:
        Sorted task ids. Importing the package is enough to answer this.
    """
    return tuple(sorted(CUBE_PLATE_TASKS))


def load_cfg(task_id: str = "SenseTwin-CubePlate-v0") -> Any:
    """Returns the config class of a task. Imports the simulator.

    Args:
        task_id: Registered task id.

    Returns:
        The task config class.
    """
    return _import(CUBE_PLATE_TASKS[task_id][0])


def load_env(task_id: str = "SenseTwin-CubePlate-v0") -> Any:
    """Returns the environment class of a task. Imports the simulator.

    Args:
        task_id: Registered task id.

    Returns:
        The environment class.
    """
    return _import(CUBE_PLATE_TASKS[task_id][1])


register()

"""The task registry: every family's declaration, aggregated in one enumerable place.

Each task family declares its own entry points next to its config and environment (``tasks.move_cup.MOVE_CUP_TASKS``)
and this module is where they are collected. It exists so that **a runner can name a task it has never imported**: the
declarations are strings, so enumerating the registry — and therefore validating a run plan — costs no simulator import
at all, which is the Module 02 §T7 requirement that a task be inspectable before anything is booted.

The **family** is the part a runner needs and a task id does not carry. Everything a family shares — the scene, the
objects, the observation surface — is what makes several of its tasks runnable in one process; two ids of one family are
variations of one scene, and the ids of two families are not. :mod:`runtime.plan` uses it to group slots into waves;
:func:`family_of` answers it without importing anything heavy.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Mapping

from tasks.daily_manipulation import DAILY_TASKS
from tasks.cube_plate import CUBE_PLATE_TASKS
from tasks.bulb import BULB_TASKS
from tasks.push import PUSH_TASKS
from tasks.button import BUTTON_TASKS
from tasks.peg import PEG_TASKS
from tasks.thread import THREAD_TASKS
from tasks.drawer import DRAWER_TASKS
from tasks.eggs import EGGS_TASKS
from tasks.fruit import FRUIT_TASKS
from tasks.ikea import IKEA_TASKS
from tasks.move_cup import MOVE_CUP_TASKS
from tasks.audio_physical import AUDIO_PHYSICAL_TASKS
from tasks.audio_motion import AUDIO_MOTION_TASKS
from tasks.audio_soft import AUDIO_SOFT_TASKS
from tasks.audio_hinge import AUDIO_HINGE_TASKS
from tasks.audio_contents import AUDIO_CONTENTS_TASKS

__all__ = [
    "FAMILIES",
    "TASKS",
    "TaskRegistration",
    "family_of",
    "load_cfg",
    "load_env",
    "register_all",
    "registration",
    "task_ids",
]

FAMILIES: dict[str, Mapping[str, tuple[str, str]]] = {
    "daily_manipulation": DAILY_TASKS,
    "audio_physical": AUDIO_PHYSICAL_TASKS,
    "audio_motion": AUDIO_MOTION_TASKS,
    "audio_soft": AUDIO_SOFT_TASKS,
    "audio_hinge": AUDIO_HINGE_TASKS,
    "audio_contents": AUDIO_CONTENTS_TASKS,
    "cube_plate": CUBE_PLATE_TASKS,
    "bulb": BULB_TASKS,
    "push": PUSH_TASKS,
    "button": BUTTON_TASKS,
    "peg": PEG_TASKS,
    "thread": THREAD_TASKS,
    "drawer": DRAWER_TASKS,
    "eggs": EGGS_TASKS,
    "fruit": FRUIT_TASKS,
    "ikea": IKEA_TASKS,
    "move_cup": MOVE_CUP_TASKS,
}
"""Family name to that family's ``task id -> (cfg entry point, env entry point)`` declaration.

A new family is added here and nowhere else: the registry derives its ids, its families and its entry points, and
:func:`register_all` gives each family the chance to register itself with gymnasium.
"""


@dataclass(frozen=True, slots=True)
class TaskRegistration:
    """One task's entry points and the scene family it belongs to.

    Attributes:
        task_id: The registered id.
        family: Scene family, e.g. ``"move_cup"``. Two tasks of one family share a scene contract and may therefore
            share a simulation; see :mod:`runtime.plan`.
        cfg_entry: ``module:attribute`` of the task's config class.
        env_entry: ``module:attribute`` of the task's environment class.
    """

    task_id: str
    family: str
    cfg_entry: str
    env_entry: str


def _build() -> dict[str, TaskRegistration]:
    """Collects every family's declaration into one table.

    Returns:
        Task id to registration.

    Raises:
        RuntimeError: If two families claim the same task id, which would make :func:`load_cfg` ambiguous.
    """
    table: dict[str, TaskRegistration] = {}
    for family, declarations in FAMILIES.items():
        for task_id, (cfg_entry, env_entry) in declarations.items():
            if task_id in table:
                raise RuntimeError(
                    f"task id {task_id!r} is declared by two families ({table[task_id].family!r} and {family!r})"
                )
            table[task_id] = TaskRegistration(
                task_id=task_id, family=family, cfg_entry=cfg_entry, env_entry=env_entry
            )
    return table


TASKS: dict[str, TaskRegistration] = _build()
"""Every registered task, by id."""


def task_ids() -> tuple[str, ...]:
    """Returns every registered task id.

    Returns:
        Sorted task ids. Importing this module is enough to answer this, with no simulator and no GPU.
    """
    return tuple(sorted(TASKS))


def registration(task_id: str) -> TaskRegistration:
    """Returns one task's registration.

    Args:
        task_id: A registered task id.

    Returns:
        The registration.

    Raises:
        KeyError: If the id is not registered; the message lists what is.
    """
    try:
        return TASKS[task_id]
    except KeyError:
        raise KeyError(f"unknown task id {task_id!r}; registered ids are {list(task_ids())}") from None


def family_of(task_id: str) -> str:
    """Returns the scene family a task belongs to.

    Args:
        task_id: A registered task id.

    Returns:
        The family name.
    """
    return registration(task_id).family


def _import(entry_point: str) -> Any:
    """Imports the object named by a ``module:attribute`` entry point.

    Args:
        entry_point: Entry point string.

    Returns:
        The referenced object.
    """
    module_name, _, attribute = entry_point.partition(":")
    return getattr(importlib.import_module(module_name), attribute)


def load_cfg(task_id: str) -> Any:
    """Returns the config **class** of a task. Imports the simulator.

    Args:
        task_id: A registered task id.

    Returns:
        The task config class, to be instantiated by the caller.
    """
    return _import(registration(task_id).cfg_entry)


def load_env(task_id: str) -> Any:
    """Returns the environment class of a task. Imports the simulator.

    Args:
        task_id: A registered task id.

    Returns:
        The environment class.
    """
    return _import(registration(task_id).env_entry)


def register_all() -> tuple[str, ...]:
    """Gives every family the chance to register its tasks with gymnasium.

    Returns:
        The registered task ids.
    """
    registered: list[str] = []
    for family in FAMILIES:
        module = importlib.import_module(f"tasks.{family}")
        register = getattr(module, "register", None)
        if register is not None:
            registered.extend(register())
    return tuple(sorted(set(registered)))

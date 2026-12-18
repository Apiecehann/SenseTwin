"""SenseTwin manipulation & SonicBench task registry with backward-compatible legacy alias resolution."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

from sensetwin.envs.audio_contents import AUDIO_CONTENTS_TASKS
from sensetwin.envs.audio_hinge import AUDIO_HINGE_TASKS
from sensetwin.envs.audio_motion import AUDIO_MOTION_TASKS
from sensetwin.envs.audio_physical import AUDIO_PHYSICAL_TASKS
from sensetwin.envs.audio_soft import AUDIO_SOFT_TASKS
from sensetwin.envs.bulb import BULB_TASKS
from sensetwin.envs.button import BUTTON_TASKS
from sensetwin.envs.cube_plate import CUBE_PLATE_TASKS
from sensetwin.envs.daily_manipulation import DAILY_TASKS
from sensetwin.envs.drawer import DRAWER_TASKS
from sensetwin.envs.eggs import EGGS_TASKS
from sensetwin.envs.fruit import FRUIT_TASKS
from sensetwin.envs.ikea import IKEA_TASKS
from sensetwin.envs.move_cup import MOVE_CUP_TASKS
from sensetwin.envs.peg import PEG_TASKS
from sensetwin.envs.push import PUSH_TASKS
from sensetwin.envs.thread import THREAD_TASKS

__all__ = [
    "FAMILIES",
    "LEGACY_TASK_ALIASES",
    "TASKS",
    "TaskRegistration",
    "family_of",
    "load_cfg",
    "load_env",
    "register_all",
    "registration",
    "resolve_task_id",
    "task_ids",
]

FAMILIES: dict[str, Mapping[str, tuple[str, str]]] = {
    "peg": PEG_TASKS,
    "drawer": DRAWER_TASKS,
    "audio_hinge": AUDIO_HINGE_TASKS,
    "cube_plate": CUBE_PLATE_TASKS,
    "move_cup": MOVE_CUP_TASKS,
    "daily_manipulation": DAILY_TASKS,
    "push": PUSH_TASKS,
    "button": BUTTON_TASKS,
    "thread": THREAD_TASKS,
    "bulb": BULB_TASKS,
    "ikea": IKEA_TASKS,
    "fruit": FRUIT_TASKS,
    "eggs": EGGS_TASKS,
    "audio_physical": AUDIO_PHYSICAL_TASKS,
    "audio_motion": AUDIO_MOTION_TASKS,
    "audio_soft": AUDIO_SOFT_TASKS,
    "audio_contents": AUDIO_CONTENTS_TASKS,
}

_SONIC_ENV_NAMES = (
    "Tap",
    "Place",
    "Slide",
    "Scrape",
    "Collide",
    "Roll",
    "RollRamp",
    "Bounce",
    "Spin",
    "Wipe",
    "SheetRub",
    "SheetFold",
    "SheetCrumple",
    "SheetDrag",
    "SoftCompress",
    "SoftStretch",
    "SoftTwist",
    "Latch",
    "Peel",
    "Tear",
    "Pour",
    "Fill",
    "Stir",
    "Slosh",
    "Shake",
    "GranularPour",
)

LEGACY_TASK_ALIASES: dict[str, str] = {
    "OSL-PegInsert-Warp-v0": "SenseTwin-PegInsert-v0",
    "OSL-DrawerCycle-Warp-v0": "SenseTwin-DrawerCycle-v0",
    "OSL-AudioHinge-Warp-v0": "SenseTwin-HingeDoor-v0",
    "OSL-CubePlate-Franka-Warp-v0": "SenseTwin-CubePlate-v0",
    "OSL-CubePlate-Franka-Warp-Play-v0": "SenseTwin-CubePlate-Play-v0",
    "OSL-MoveCup-Franka-Warp-v0": "SenseTwin-MoveCup-v0",
    "OSL-MoveCup-Franka-Warp-Play-v0": "SenseTwin-MoveCup-Play-v0",
    "OSL-MoveCup-Franka-Warp-Tactile-v0": "SenseTwin-MoveCup-Tactile-v0",
    "OSL-HangMug-Warp-v0": "SenseTwin-HangMug-v0",
    "OSL-ObstaclePickPlace-Warp-v0": "SenseTwin-ObstaclePickPlace-v0",
    "OSL-ClothQuarterFold-Warp-v0": "SenseTwin-ClothFold-v0",
    "OSL-PushBlock-Warp-v0": "SenseTwin-PushBlock-v0",
    "OSL-SpringButton-Warp-v0": "SenseTwin-SpringButton-v0",
    "OSL-ThreadCycle-Warp-v0": "SenseTwin-ThreadCycle-v0",
    "OSL-Bulb-Warp-v0": "SenseTwin-Bulb-v0",
    "OSL-IkeaTable-Warp-v0": "SenseTwin-IkeaTable-v0",
    "OSL-SliceFruit-Warp-v0": "SenseTwin-SliceFruit-v0",
    "OSL-EggCarton-Warp-v0": "SenseTwin-EggCarton-v0",
    **{f"OSL-Audio{name}-Warp-v0": f"SenseTwin-Sonic-{name}-v0" for name in _SONIC_ENV_NAMES},
}


@dataclass(frozen=True, slots=True)
class TaskRegistration:
    task_id: str
    family: str
    cfg_entry: str
    env_entry: str


def _build() -> dict[str, TaskRegistration]:
    table: dict[str, TaskRegistration] = {}
    for family, declarations in FAMILIES.items():
        for task_id, (cfg_entry, env_entry) in declarations.items():
            table[task_id] = TaskRegistration(
                task_id=task_id, family=family, cfg_entry=cfg_entry, env_entry=env_entry
            )
    return table


TASKS: dict[str, TaskRegistration] = _build()


def resolve_task_id(task_id: str) -> str:
    """Return canonical `SenseTwin-*-v0` ID, transparently mapping legacy `OSL-*-v0` aliases."""
    return LEGACY_TASK_ALIASES.get(task_id, task_id)


def task_ids() -> tuple[str, ...]:
    """Return all canonical registered SenseTwin task IDs."""
    return tuple(sorted(set(TASKS) | set(_benchmark_tasks())))


def registration(task_id: str) -> TaskRegistration:
    canonical = resolve_task_id(task_id)
    if canonical in _benchmark_tasks():
        return TaskRegistration(
            task_id=canonical,
            family="sim2real_bench",
            cfg_entry="benchmark",
            env_entry="benchmark",
        )
    try:
        return TASKS[canonical]
    except KeyError:
        raise KeyError(f"unknown task id {task_id!r}; registered ids are {list(task_ids())}") from None


def family_of(task_id: str) -> str:
    return registration(task_id).family


def _import(entry_point: str) -> Any:
    module_name, _, attribute = entry_point.partition(":")
    return getattr(importlib.import_module(module_name), attribute)


def load_cfg(task_id: str) -> Any:
    task_id = resolve_task_id(task_id)
    if task_id in _benchmark_tasks():
        from sensetwin.envs.sim2real_bench.benchmark_config import (
            benchmark_cfg,
        )

        task = _benchmark_tasks()[task_id]
        return lambda: benchmark_cfg(task)
    return _import(registration(task_id).cfg_entry)


def load_env(task_id: str) -> Any:
    task_id = resolve_task_id(task_id)
    if task_id in _benchmark_tasks():
        from sensetwin.envs.sim2real_bench.benchmark_env import (
            BenchmarkEnv,
        )

        return BenchmarkEnv
    return _import(registration(task_id).env_entry)


def register_all() -> tuple[str, ...]:
    import gymnasium as gym
    registered: list[str] = []
    for family in FAMILIES:
        module = importlib.import_module(f"sensetwin.envs.{family}")
        register = getattr(module, "register", None)
        if register is not None:
            registered.extend(register())
    for old_id, new_id in LEGACY_TASK_ALIASES.items():
        if old_id not in gym.registry and new_id in TASKS:
            reg = TASKS[new_id]
            gym.register(
                id=old_id,
                entry_point=reg.env_entry,
                disable_env_checker=True,
                kwargs={"env_cfg_entry_point": reg.cfg_entry},
            )
    BenchmarkEnv = load_env("tac_06_credit_card_pos")
    for task_id in _benchmark_tasks():
        if task_id not in gym.registry:
            gym.register(
                id=task_id,
                entry_point=BenchmarkEnv,
                disable_env_checker=True,
            )
        registered.append(task_id)
    return tuple(sorted(set(registered)))


@lru_cache(maxsize=1)
def _benchmark_tasks() -> dict[str, Any]:
    from sensetwin.envs.sim2real_bench import all_tasks

    from sensetwin.envs.sim2real_bench import legacy_all_tasks

    return {**legacy_all_tasks(), **all_tasks()}

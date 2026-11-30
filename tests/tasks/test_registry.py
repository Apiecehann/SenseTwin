"""The task registry: every family's declarations, enumerable and resolvable.

Two things are pinned here. First, that enumerating tasks does **not** import the stack — the Module 02 §T7 requirement,
checked in a subprocess because any in-process check would be contaminated by whatever the rest of the suite has already
imported. Second, that the entry points a runner resolves are the classes the families declare, since that is what lets
`tools/run_task.py` and the plan runner drive a task they were not written for.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tasks import registry
from tasks.move_cup import MOVE_CUP_TASKS

REPO_ROOT = Path(__file__).resolve().parents[2]

HEAVY = ("isaaclab", "isaaclab_newton", "newton", "warp", "omni", "pxr", "torch")


def test_the_registry_enumerates_every_task_without_importing_the_stack():
    """A registry that needs the simulator to list task ids cannot be used to plan a sweep before spending GPU time."""
    program = (
        "import sys;"
        "import tasks.registry as r;"
        "ids = r.task_ids();"
        "heavy = [m for m in %r "
        "if any(name == m or name.startswith(m + '.') for name in sys.modules)];"
        "print(ids);"
        "print(heavy)" % (HEAVY,)
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)},
    )
    lines = completed.stdout.strip().splitlines()
    assert "OSL-MoveCup-Franka-Warp-v0" in lines[0]
    assert lines[-1] == "[]", f"importing the registry pulled in {lines[-1]}"


def test_every_declared_id_is_registered_once_and_carries_its_family():
    declared = [task_id for family in registry.FAMILIES.values() for task_id in family]

    assert sorted(declared) == list(registry.task_ids())
    assert registry.family_of("OSL-MoveCup-Franka-Warp-v0") == "move_cup"
    assert registry.family_of("OSL-MoveCup-Franka-Warp-Play-v0") == "move_cup"
    assert set(MOVE_CUP_TASKS) == set(registry.FAMILIES["move_cup"])


def test_the_entry_points_resolve_to_the_classes_the_family_declares():
    registration = registry.registration("OSL-MoveCup-Franka-Warp-v0")
    assert registration.cfg_entry == MOVE_CUP_TASKS["OSL-MoveCup-Franka-Warp-v0"][0]
    assert registry.load_cfg("OSL-MoveCup-Franka-Warp-v0").__name__ == "MoveCupCfg"
    assert registry.load_env("OSL-MoveCup-Franka-Warp-Play-v0").__name__ == "MoveCupEnv"

    # The play variant is a *different config class* over the same environment, which is exactly the case the registry
    # exists for: a runner names the id and gets both halves without knowing the family.
    assert registry.load_cfg("OSL-MoveCup-Franka-Warp-Play-v0").__name__ == "MoveCupPlayCfg"
    assert registry.load_env("OSL-MoveCup-Franka-Warp-v0").__name__ == "MoveCupEnv"


def test_an_unknown_id_lists_what_is_registered():
    with pytest.raises(KeyError) as caught:
        registry.registration("OSL-Nope-v0")
    assert "OSL-MoveCup-Franka-Warp-v0" in str(caught.value)

    with pytest.raises(KeyError):
        registry.load_cfg("OSL-Nope-v0")


def test_register_all_covers_the_same_ids():
    import gymnasium as gym

    registered = registry.register_all()
    assert registered == registry.task_ids()
    for task_id in registered:
        assert task_id in gym.registry

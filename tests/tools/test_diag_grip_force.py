"""`tools/diag_grip_force.py`: what the run's `--seed` reaches.

**Why this file exists.** The tool presses the same contact several times and compares the presses, so the layout has to
be held; that is what `--seed` is for. It has to arrive **through the config** to do it, because building the scene
seeds every generator from `cfg.seed` (`InstanceCfg.apply` writes it, upstream's `configure_seed` reads it), and the
build is the last writer. The tool used to seed `torch` before the build instead, so every value of `--seed` ran at the
task config's own default: a flag that changed nothing while reading as if it changed something.

The contact law itself is a runtime measurement, which is what the tool is for and what this file does not repeat. What
is pinned here is only the wiring, and the scene constructor is stubbed so it costs nothing and needs no GPU.
"""

from __future__ import annotations

from typing import Any

import pytest

from tools import diag_grip_force


def test_the_seed_lands_in_the_config_the_scene_is_built_from(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--seed 3` is the seed the scene is *built* with, not only the one the tool prints."""
    captured: dict[str, Any] = {}

    class _Captured:
        def __init__(self, cfg: Any) -> None:
            captured["cfg"] = cfg

    monkeypatch.setattr(diag_grip_force, "MoveCupEnv", _Captured)
    args = diag_grip_force.parser().parse_args(["--seed", "3"])
    diag_grip_force.build(args, 0.020)
    assert captured["cfg"].seed == 3


def test_the_seed_defaults_to_what_a_bare_task_config_holds() -> None:
    """The flag defaults to `7`, which is `InstanceCfg`'s own default, so the two cannot disagree by default."""
    assert diag_grip_force.parser().parse_args([]).seed == 7

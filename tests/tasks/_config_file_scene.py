"""What every config-file case starts from: the two shipped sheets and the file a body of settings becomes.

`tests/tasks/test_config_file.py` and the files beside it each judge one statement a file may make, so the constants
and the four helpers they all open a case with live here rather than being restated in each: the movement config, one
of the shipped sheet's own sensor entries, a ``sensors:`` block as text, and the write-then-load pair.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from tasks.config_file import load_task_config, read_task_config

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = REPO_ROOT / "examples" / "configs" / "move-cup.yml"
SENSORS = REPO_ROOT / "examples" / "configs" / "sensors.yml"

TASK = "OSL-MoveCup-Franka-Warp-v0"
PLAY_TASK = "OSL-MoveCup-Franka-Warp-Play-v0"


def _move_cup():
    from tasks.move_cup.cfg import MoveCupCfg

    return MoveCupCfg()


def _entry(name: str) -> dict:
    """Returns one of the shipped sheet's own sensor entries, as the plain mapping a file states.

    The sheet is the one home of the two measured mounts (`docs/04-hardware` §13.1), so a case that needs the pair —
    or the pair with one field changed — starts from the sheet's own entry rather than restating a mount here.
    """
    entries = read_task_config(EXAMPLE).settings["sensors"]["entries"]
    return dict(next(entry for entry in entries if entry["name"] == name))


def _sensors(*entries: dict, **block) -> str:
    """Returns a ``sensors:`` block as file text: one entry per mapping given, plus the run-wide block fields."""
    return yaml.safe_dump({"sensors": {"entries": list(entries), **block}}, sort_keys=False)


def _write(tmp_path: Path, text: str, name: str = "cfg.yml") -> Path:
    """Writes a config file. The task key is not added: every case spells out the file it means."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _load(tmp_path: Path, body: str, task: str = TASK):
    """Loads a file for one task from a body of settings."""
    return load_task_config(_write(tmp_path, f"task: {task}\n{body}"))

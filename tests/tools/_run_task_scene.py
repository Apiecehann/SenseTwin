"""The shipped sheet and the temporary sheets every case in this directory hands the run tool.

`tests/tools/test_run_task_flags.py` and the three test files beside it all hand the tool a task sheet, and the sensors
a run reads are the shipped sheet's own statement (`docs/02-tasks` §13), so the few things all of them state the same
way live here rather than being restated - the sheet's own settings, the writer that replaces one of them, and the
short and camera-less sheets the run-level cases are handed.
"""

from __future__ import annotations

from pathlib import Path

TASK = "OSL-MoveCup-Franka-Warp-v0"

SHEET = Path(__file__).resolve().parents[2] / "examples" / "configs" / "move-cup.yml"
"""The shipped sheet, and the only place this project's sensors are stated.

A task class no longer carries a sensor of its own (`docs/02-tasks` §13), and the task's MDP reads one *by name* —
`gripper_contact_forces` asks the scene for `contact` at the first reset — so every temporary sheet below is composed
from this one rather than written out: a run with no `sensors:` block is a run whose contact term raises, which is a
property of the task rather than of the flag under test.
"""


def _sheet_settings() -> dict:
    """Returns the shipped sheet's own settings, untyped: what a temporary sheet below is copied from."""
    from tasks.config_file import read_task_config

    spec = read_task_config(SHEET)
    return {"task": spec.task_id, **spec.settings}


def _write_sheet(tmp_path: Path, name: str, **settings) -> str:
    """Writes the shipped sheet with the named top-level settings replaced, and returns its path.

    A file and not a mutated config, because these tests are about what a run *is handed*: the sensors are the shipped
    ones unless the caller below says otherwise, and every number a run reads stays the sheet's own.
    """
    import yaml

    path = tmp_path / name
    path.write_text(yaml.safe_dump({**_sheet_settings(), **settings}, sort_keys=False), encoding="utf-8")
    return str(path)


def _short_config(tmp_path: Path) -> str:
    """Writes the shipped sheet with a one-second horizon and returns its path.

    What a run-level test asserts on is what the run *wrote*, so the task's own horizon is physics nobody reads while a
    `--max-steps 4` cap already bounds the loop; the sensors are the sheet's, because the task reads them by name and a
    run without them cannot take a step.
    """
    settings = _sheet_settings()
    return _write_sheet(tmp_path, "short.yml", episode={**settings["episode"], "length_s": 1.0})


def _no_camera_config(tmp_path: Path) -> str:
    """Writes the shipped sheet with its camera entries dropped and returns its path.

    The camera tier is a task's declaration, so a sheet can state the sensors that are not cameras and leave the run
    nothing to record — and it *has* to state the contact ones: they are what the controller's grip check reads, and the
    task's own `gripper_contact_forces` term asks the scene for `contact` by name at the first reset.

    The horizon is `_short_config`'s and for the same reason: what a case here reads is what a run *wrote*, and the
    shipped sheet's 22-second episode is physics no assertion below reads - and this sheet is one a collection steps
    twice.
    """
    settings = _sheet_settings()
    sensors = settings["sensors"]
    keep = [entry for entry in sensors["entries"] if entry["kind"] != "camera"]
    assert keep, "the shipped sheet declares no non-camera sensor to keep"
    return _write_sheet(
        tmp_path,
        "no_cameras.yml",
        episode={**settings["episode"], "length_s": 1.0},
        sensors={**sensors, "entries": keep},
    )

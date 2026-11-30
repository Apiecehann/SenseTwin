"""`tools/bench_scale.py` reads the two scene files the runner does, before it measures anything.

A width curve is a property of a scene, so the scene has to be statable: `--task-config` is how a variant's curve is
measured and `--sensor-config` is how the curve of a scene that observes cameras is. Both are resolved before the first
width's build — `read_task_config` and `read_views_config` need no simulator — which is what makes these cases cheap
enough to be unit tests: a bad file costs a message and no GPU time.

The measurement itself needs a device and is not here; `docs/08-runtime.md` §4 holds what it measures.
"""

from __future__ import annotations

from pathlib import Path

import pytest

TASK = "OSL-MoveCup-Franka-Warp-Play-v0"


def _write(tmp_path: Path, text: str, name: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_a_task_file_that_cannot_be_read_is_a_usage_error(tmp_path, capsys):
    """The scene is resolved first, so a broken file costs one message rather than a build per width."""
    from tools.bench_scale import main

    assert main(["--task-config", str(tmp_path / "absent.yml")]) == 3
    assert "cannot be read" in capsys.readouterr().err


def test_a_sensor_file_that_cannot_be_read_is_a_usage_error(tmp_path, capsys):
    """The roles are read the same way, and an unknown role is the file's error and not a traceback."""
    from tools.bench_scale import main

    bad = _write(tmp_path, "roles:\n  - {name: wrist, role: watch}\n", "bad.yml")
    assert main(["--sensor-config", str(bad)]) == 3
    assert "a role is one of" in capsys.readouterr().err


def test_a_task_id_and_a_task_file_are_mutually_exclusive(tmp_path, capsys):
    """One measurement, one scene: the two ways of naming it are one group at the parser."""
    from tools.bench_scale import main

    path = _write(tmp_path, f"task: {TASK}\n", "task.yml")
    with pytest.raises(SystemExit):
        main(["--task", TASK, "--task-config", str(path)])
    assert "not allowed with" in capsys.readouterr().err

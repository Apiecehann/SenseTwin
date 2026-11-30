"""``tools/run_task.py --task-config`` is wired to the loader, and a bad file costs a message rather than a build.

The two cases here are the ones the runner resolves **before it constructs anything**, which is what makes them
testable without a GPU and is also why the order is what it is: the task id is read first, so a file that cannot be read
or that names a task nothing registered exits ``3`` without creating a run directory, without touching the asset cache
and without building a scene. Everything downstream — the run directory, the plan probe, the environment — is keyed by
the task id that came out of the file.

The third case is the other half of naming a task: ``--task`` and ``--task-config`` are mutually exclusive, so a run
cannot be handed two tasks and quietly use one of them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

TASK = "OSL-MoveCup-Franka-Warp-v0"


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_config_file_that_cannot_be_read_is_a_usage_error(tmp_path, capsys):
    from tools.run_task import main

    run_root = tmp_path / "runs"
    code = main(["--task-config", str(tmp_path / "absent.yml"), "--run-root", str(run_root)])
    assert code == 3
    assert "cannot be read" in capsys.readouterr().err
    assert not run_root.exists(), "a usage error still made a run directory"


def test_a_config_file_naming_an_unregistered_task_is_a_usage_error(tmp_path, capsys):
    from tools.run_task import main

    path = _write(tmp_path, "task: OSL-Nope-v0\n")
    code = main(["--task-config", str(path), "--run-root", str(tmp_path / "runs")])
    assert code == 3
    err = capsys.readouterr().err
    assert "unknown task id" in err
    assert TASK in err, "the refusal does not say which ids are registered"


def test_the_task_id_and_the_config_file_are_mutually_exclusive(tmp_path, capsys):
    from tools.run_task import main

    path = _write(tmp_path, f"task: {TASK}\n")
    with pytest.raises(SystemExit):
        main(["--task", TASK, "--task-config", str(path)])
    assert "not allowed with" in capsys.readouterr().err


def test_default_run_builds_factory_cameras_without_changing_task_physics(tmp_path, monkeypatch):
    from tools.run_task_args import parser, read_task_sheet
    from tasks.registry import load_cfg

    monkeypatch.chdir(tmp_path)
    sheet, cfg, task_id = read_task_sheet(parser("factory defaults").parse_args([]))
    baseline = load_cfg(TASK)()
    assert sheet.path.name == "move-cup-factory.yml"
    assert task_id == TASK
    assert cfg.scenery == "factory"
    assert cfg.sensors.views == ("wrist", "scene")
    assert all(cfg.sensors.backend_of(view).name == "ovrtx" for view in cfg.sensors.views)
    assert cfg.robot == baseline.robot
    assert cfg.cup_spawn_mode == baseline.cup_spawn_mode
    assert cfg.scene.table.spawn.size == baseline.scene.table.spawn.size
    assert cfg.episode.length_s == baseline.episode.length_s
    assert cfg.episode.success_hold_s == baseline.episode.success_hold_s
    assert cfg.goal_gap == baseline.goal_gap
    assert cfg.success_min_side_gap == baseline.success_min_side_gap


def test_explicit_task_id_keeps_its_minimal_scene():
    from tools.run_task_args import parser, read_task_sheet

    sheet, cfg, task_id = read_task_sheet(parser("factory defaults").parse_args(["--task", TASK]))
    assert sheet is None
    assert task_id == TASK
    assert cfg.scenery == ""
    assert cfg.sensors.views == ()


def test_explicit_task_sheet_replaces_factory_defaults():
    from tools.run_task_args import parser, read_task_sheet

    path = Path(__file__).resolve().parents[2] / "examples/configs/move-cup.yml"
    sheet, cfg, task_id = read_task_sheet(parser("factory defaults").parse_args(["--task-config", str(path)]))
    assert sheet.path == path
    assert task_id == TASK
    assert cfg.scenery == ""
    assert cfg.sensors.views == ("wrist", "scene")
    assert cfg.sensors.renderer == "newton_warp"

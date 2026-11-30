"""Every requested interaction resolves to an explicit scene and controller."""

from pathlib import Path
import numpy as np
import yaml
from tasks.audio_physical.catalog import TASKS
from tasks.registry import registration
from tools.audio_suite_result import completed_successes

ROOT = Path(__file__).resolve().parents[2]


def test_all_32_have_the_declared_factory_scene():
    assert len(TASKS) == 32
    assert [t.number for t in TASKS.values()] == list(range(1, 33))
    for task in TASKS.values():
        assert registration(task.task_id).cfg_entry
        if task.config_path is not None:
            sheet = yaml.safe_load((ROOT / task.config_path).read_text())
            assert sheet["task"] == task.task_id
            assert sheet["scenery"] == "factory-audio"
            camera = next(e for e in sheet['sensors']['entries'] if e['kind'] == 'camera')
            direction = np.asarray(camera['eye']) - camera['lookat']
            reference = np.array([.46, -.68, .41])
            np.testing.assert_allclose(direction/np.linalg.norm(direction),
                                       reference/np.linalg.norm(reference), atol=1e-7)
            assert camera['lookat'][:2] == [0.48, -0.02]
            assert camera['fov_deg'] == 46.0
            assert (camera['width'], camera['height'], camera['up']) == (1280, 720, [0., 0., 1.])
        else:
            from tasks.registry import load_cfg

            cfg = load_cfg(task.task_id)()
            assert cfg.scenery == "factory"
            assert cfg.sensors.renderer == "ovrtx"
            assert cfg.sensors.views == ("scene",)
            assert {entry.name for entry in cfg.sensors.of_kind("contact")} == {"contact", "hand_contact"}


def test_tap_uses_registered_task_without_a_yaml():
    assert TASKS["tap"].selector_args == ("--task", "OSL-AudioTap-Warp-v0")
    assert TASKS["tap"].config_path is None
    assert not (ROOT / "examples/configs/audio-tap.yml").exists()


def test_missing_success_evidence_cannot_pass():
    assert completed_successes({}) == (0, 0)
    assert completed_successes({"episodes": 1, "successes": 0}) == (0, 1)


def test_new_unfinished_trial_does_not_inherit_an_older_success(tmp_path):
    from tools.audio_suite_result import latest_status

    old = tmp_path / "task" / "20261021-010000"
    old.mkdir(parents=True)
    (old / "summary.json").write_text('{"successes":1,"episodes":1}')
    assert latest_status(tmp_path) == ("passed", 1, 1)
    newer = tmp_path / "task" / "20261021-020000"
    newer.mkdir()
    (newer / "config.json").write_text("{}")
    assert latest_status(tmp_path) == ("unfinished", 0, 0)


def test_configs_and_controllers_resolve_before_booting_a_scene():
    from tasks.registry import load_cfg
    from control import build_controller

    for task in TASKS.values():
        cfg = load_cfg(task.task_id)()
        assert cfg.meta.task_id == task.task_id
        assert callable(build_controller(task.controller).act)

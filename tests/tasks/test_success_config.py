"""Success settings reach termination terms, recorded semantics, and instance overrides."""

from __future__ import annotations

import pytest
import yaml

from tasks.cfg import EpisodeCfg
from tasks.config_file import ConfigFileError, load_task_config
from runtime.cfg import InstanceCfg, PHYSICS_PRESETS, PhysicsPreset


@pytest.fixture(params=["move_cup", "cube_plate"])
def family(request):
    if request.param == "move_cup":
        from tasks.move_cup.cfg import MoveCupCfg
        from tasks.move_cup.task import MoveCupTask
        return MoveCupCfg, MoveCupTask
    from tasks.cube_plate.cfg import CubePlateCfg
    from tasks.cube_plate.task import CubePlateTask
    return CubePlateCfg, CubePlateTask


def test_default_preserves_thirty_steps_and_records_one_second(family):
    cfg_type, task_type = family
    cfg = cfg_type()
    task = task_type(cfg)
    assert cfg.episode.success_hold_s == 1.0
    assert cfg.terminations.success.params["hold_steps"] == 30
    assert cfg.sim.dt * cfg.decimation * 30 == pytest.approx(1.0)
    assert task.record_spec()["success"]["hold_s"] == 1.0
    assert task.metrics()["Task/threshold_hold_s"] == 1.0


@pytest.mark.parametrize(("seconds", "steps"), [(0.0, 1), (0.5, 15), (0.51, 16), (2.0, 60)])
def test_yaml_hold_time_reaches_term_and_record(family, tmp_path, seconds, steps):
    cfg_type, task_type = family
    path = tmp_path / "task.yml"
    path.write_text(yaml.safe_dump({
        "task": cfg_type().meta.task_id,
        "episode": {"success_hold_s": seconds},
    }))
    cfg = load_task_config(path)
    assert cfg.terminations.success.params["hold_steps"] == steps
    assert task_type(cfg).record_spec()["success"]["hold_s"] == seconds


def test_every_success_threshold_reaches_runtime_and_record(family, tmp_path):
    cfg_type, task_type = family
    # config field -> (nondefault value, runtime term key, serialized spec key)
    thresholds = {
        "success_upright_threshold": (0.80, "upright_threshold", "upright_threshold"),
        "success_gripper_open_ratio": (0.75, "gripper_open_ratio", "gripper_open_ratio"),
        "success_max_object_speed": (0.02, "max_speed", "max_object_speed"),
    }
    if cfg_type.__name__ == "MoveCupCfg":
        thresholds.update({
            "success_x_tolerance": (0.06, "x_tolerance", "x_tolerance"),
            "success_table_height_tolerance": (0.02, "table_height_tolerance", "table_height_tolerance"),
            "success_min_side_gap": (0.07, "min_side_gap", "min_side_gap"),
        })
    else:
        thresholds["success_height_margin"] = (0.006, "height_margin", "height_margin")
    path = tmp_path / "task.yml"
    path.write_text(yaml.safe_dump({
        "task": cfg_type().meta.task_id,
        **{name: values[0] for name, values in thresholds.items()},
    }))
    cfg = load_task_config(path)
    record = task_type(cfg).record_spec()
    for value, term_key, spec_key in thresholds.values():
        assert cfg.terminations.success.params[term_key] == value
        assert record["success"][spec_key] == value
    assert record["spec_hash"] != task_type(cfg_type()).record_spec()["spec_hash"]
    # Derivation must not mutate another instance or the class-level defaults.
    assert cfg_type().terminations.success.params["max_speed"] == 0.05


def test_instance_reapplication_rebinds_overrides_and_control_period(family, monkeypatch):
    cfg_type, task_type = family
    cfg = cfg_type()
    cfg.episode.success_hold_s = 2.0
    cfg.success_max_object_speed = 0.02
    # Synthetic timing exercises the conversion; production manipulation presets
    # are separately required to keep the expert's 30 Hz control rate.
    monkeypatch.setitem(PHYSICS_PRESETS, "success-test", PhysicsPreset(
        name="success-test", physics_hz=600.0, control_hz=60.0, solver_us=166.7,
    ))
    InstanceCfg(physics_preset="success-test").apply(cfg)
    assert cfg.terminations.success.params["hold_steps"] == 120
    assert cfg.terminations.success.params["max_speed"] == 0.02
    assert task_type(cfg).record_spec()["success"]["hold_s"] == 2.0
    InstanceCfg().apply(cfg)
    assert cfg.terminations.success.params["hold_steps"] == 60


@pytest.mark.parametrize(("key", "value"), [("hold_steps", 12), ("max_speed", 0.02)])
def test_conflicting_nested_term_override_is_refused(family, tmp_path, key, value):
    cfg_type, _ = family
    path = tmp_path / "task.yml"
    path.write_text(yaml.safe_dump({
        "task": cfg_type().meta.task_id,
        "terminations": {"success": {"params": {key: value}}},
    }))
    with pytest.raises(ConfigFileError, match=key):
        load_task_config(path)


def test_matching_nested_term_value_still_loads(family, tmp_path):
    cfg_type, _ = family
    path = tmp_path / "task.yml"
    path.write_text(yaml.safe_dump({
        "task": cfg_type().meta.task_id,
        "success_max_object_speed": 0.02,
        "terminations": {"success": {"params": {"max_speed": 0.02}}},
    }))
    assert load_task_config(path).terminations.success.params["max_speed"] == 0.02


@pytest.mark.parametrize("seconds", [-0.1, float("nan"), float("inf")])
def test_invalid_hold_duration_is_refused(family, seconds):
    cfg_type, _ = family
    with pytest.raises(ValueError, match="episode.success_hold_s"):
        cfg_type(episode=EpisodeCfg(success_hold_s=seconds))


@pytest.mark.parametrize(
    ("seconds", "step_dt", "steps"),
    [(23 / 30, (1 / 600) * 20, 23), (4.15, 1 / 60, 249)],
)
@pytest.mark.parametrize("extra_seconds", [0.0, 1e-9], ids=["exact-boundary", "past-boundary"])
def test_hold_duration_at_a_control_sample_boundary(seconds, step_dt, steps, extra_seconds):
    """Float division must neither add an exact-boundary sample nor erase a real excess duration."""
    episode = EpisodeCfg(success_hold_s=seconds + extra_seconds)
    expected = steps + (1 if extra_seconds else 0)
    assert episode.success_hold_steps(step_dt) == expected

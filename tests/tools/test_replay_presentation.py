"""Presentation must re-render pixels without changing the measured experiment."""
from types import SimpleNamespace

import numpy as np
import pytest

from recording.schema import RecordingError
from hardware.sensors.kinds import SensorCfg
from tasks.cfg_sensors import SensorsCfg
from tools.replay_presentation import episode_rows, presentation_cameras, render_presentation


def source_config(width=320, height=240):
    return SimpleNamespace(sensors=SensorsCfg(entries=(
        SensorCfg(name="scene", kind="camera", bind="world",
                  eye=(1.62, -1.34, 1.02), lookat=(.56, 0., .05), up=(0., 0., 1.),
                  projection="perspective", fov_deg=58.109208, width=width, height=height,
                  role="observe", update_period=.1),
        SensorCfg(name="contact", kind="contact", bodies="panda_.*finger"),
    )))


@pytest.mark.parametrize("size,expected", [
    ((64, 64), (2048, 2048)),
    ((320, 240), (2048, 1536)),
])
def test_native_grid_keeps_optics_mount_and_non_camera_sensors(size, expected):
    cfg = source_config(*size)
    before = cfg.sensors.resolved_mounts()[0]
    contacts = tuple(e for e in cfg.sensors.entries if e.kind != "camera")
    dimensions = presentation_cameras(cfg, 2048)
    after = cfg.sensors.resolved_mounts()[0]
    assert (after.width, after.height) == expected
    assert after.width * before.height == after.height * before.width
    assert after.focal_length / after.horizontal_aperture == pytest.approx(
        before.focal_length / before.horizontal_aperture)
    assert after.position == before.position
    assert after.forward == before.forward
    assert after.up == before.up
    assert tuple(e for e in cfg.sensors.entries if e.kind != "camera") == contacts
    assert cfg.sensors.observe == ()
    assert dimensions[before.name]["source"] == [before.width, before.height]


@pytest.mark.parametrize("size", [0, 1, -2, 2047, 2050])
def test_incompatible_pixel_grid_is_refused_without_mutating_source(size):
    cfg = source_config()
    entries = cfg.sensors.entries
    with pytest.raises(ValueError):
        presentation_cameras(cfg, size)
    assert cfg.sensors.entries == entries


def test_episodes_keep_source_outcome_and_do_not_claim_partial_success():
    failed = SimpleNamespace(step=3, length=4, env_id=0, success=False,
                             extra={"seed": 200, "trial": 0, "terminated": False})
    success = SimpleNamespace(step=6, length=3, env_id=0, success=True,
                              extra={"seed": 201, "trial": 1, "terminated": True})
    recording = SimpleNamespace(steps=np.arange(7), rows=7, events=[failed, success])
    assert episode_rows(recording, 2) == []
    partial = episode_rows(recording, 5)
    assert len(partial) == 1 and partial[0][:2] == (0, 4)
    assert partial[0][3]["outcome"] == "failed"
    complete = episode_rows(recording, 7)
    assert complete[1][:2] == (4, 7)
    assert complete[1][3]["stem"] == "seed-000201-success"
    assert complete[1][3]["steps"] == 3
    assert recording.events == [failed, success]


def test_wrong_source_config_refused_before_building_or_writing(tmp_path):
    cfg = source_config(64, 64)
    entries = cfg.sensors.entries
    recording = SimpleNamespace(identity={"spec_hash": "wrong-spec"})
    out = tmp_path / "presentation"
    with pytest.raises(RecordingError, match="original task/sensor config"):
        render_presentation(recording, cfg, SimpleNamespace(task_class=lambda cfg:
                            SimpleNamespace(spec=SimpleNamespace(spec_hash=lambda: "expected-spec"))), out=out,
                            rows=3, long_edge=2048, crf=16, warmup_frames=0,
                            presentation_views=["unvalidated-extra-view"])
    assert not out.exists()
    assert cfg.sensors.entries == entries

def test_extra_presentation_view_preserves_original_camera_and_adds_no_policy_input():
    from tools.replay_presentation_config import add_presentation_cameras, read_presentation_config
    from tasks.appearance import AppearanceCfg
    cfg = source_config(64, 64)
    cfg.appearance = AppearanceCfg()
    original = cfg.sensors.entries[0]
    profile = read_presentation_config("examples/replay_render/presentation.yml")
    add_presentation_cameras(cfg, profile)
    dimensions = presentation_cameras(cfg, 2048)
    assert cfg.sensors.entries[0].eye == original.eye
    assert dimensions["scene"]["render"] == [2048, 2048]
    assert dimensions["closeup"]["render"] == [2048, 1536]
    assert cfg.sensors.observe == ()
    assert profile.shadows
    with pytest.raises(ValueError, match="collide"):
        add_presentation_cameras(cfg, profile)


def test_presentation_sheet_cannot_change_physics_or_claim_observed_camera(tmp_path):
    from deps.settings import ConfigFileError
    from tools.replay_presentation_config import read_presentation_config
    bad = tmp_path / "bad.yml"
    bad.write_text("contact_ke: 1\n")
    with pytest.raises(ConfigFileError):
        read_presentation_config(bad)
    bad.write_text("cameras:\n  - name: closeup\n    kind: camera\n    role: observe\n")
    with pytest.raises((ConfigFileError, ValueError)):
        read_presentation_config(bad)


def test_state_only_presentation_checks_geometry_and_retains_declared_source_views():
    from tools.replay_presentation import presentation_source_views
    cfg = source_config()
    entries = cfg.sensors.entries
    recording = SimpleNamespace(identity={
        "spec_hash": "without-camera-groups",
        "geometry_hash": "same-physical-task",
        "cameras": {"state_only": True, "declared_views": ["scene"]},
    })
    def task_class(config):
        return SimpleNamespace(spec=SimpleNamespace(
            spec_hash=lambda: "with-camera-groups",
            geometry_hash=lambda: "same-physical-task"))
    assert presentation_source_views(recording, cfg, task_class) == ["scene"]
    assert cfg.sensors.entries == entries


@pytest.mark.parametrize("geometry,views", [
    (None, ["scene"]), ("different-task", ["scene"]),
    ("same-physical-task", []), ("same-physical-task", ["missing-view"]),
])
def test_state_only_presentation_refuses_changed_task_or_missing_camera(geometry, views):
    from tools.replay_presentation import presentation_source_views
    cfg = source_config()
    entries = cfg.sensors.entries
    recording = SimpleNamespace(identity={
        "geometry_hash": geometry,
        "cameras": {"state_only": True, "declared_views": views},
    })
    task_class = lambda config: SimpleNamespace(spec=SimpleNamespace(
        geometry_hash=lambda: "same-physical-task"))
    with pytest.raises(RecordingError):
        presentation_source_views(recording, cfg, task_class)
    assert cfg.sensors.entries == entries


def test_selecting_extra_view_keeps_contacts_and_its_exact_camera_settings():
    from tools.replay_presentation import select_presentation_views
    from tools.replay_presentation_config import add_presentation_cameras, read_presentation_config
    cfg = source_config(1280, 720)
    profile = read_presentation_config("examples/configs/charger-presentation.yml")
    contact = cfg.sensors.entries[1]
    add_presentation_cameras(cfg, profile)
    original = cfg.sensors.entries
    assert select_presentation_views(cfg, ["scene", "inspection"]) == ["scene", "inspection"]
    assert cfg.sensors.entries == original
    assert select_presentation_views(cfg, ["scene", "inspection"], ["inspection"]) == ["inspection"]
    assert cfg.sensors.entries == (contact, profile.cameras[1])
    assert presentation_cameras(cfg, 1280) == {"inspection": {"source": [1280, 960], "render": [1280, 960]}}


@pytest.mark.parametrize("selection", [[], ["absent"], ["scene", "scene"], ["contact"]])
def test_invalid_presentation_selection_does_not_mutate_camera_config(selection):
    from tools.replay_presentation import select_presentation_views
    cfg = source_config()
    before = cfg.sensors.entries
    with pytest.raises(ValueError):
        select_presentation_views(cfg, ["scene"], selection)
    assert cfg.sensors.entries == before


def test_presentation_view_cli_requires_presentation_and_preserves_order(capsys):
    from tools.replay_render import EXIT_USAGE, main, parse_args
    base = ["--recording", "unused", "--task-config", "unused"]
    assert parse_args(base).presentation_view is None
    args = parse_args(base+["--presentation-out", "unused", "--presentation-view", "detail",
                           "--presentation-view", "scene"])
    assert args.presentation_view == ["detail", "scene"]
    assert main(base+["--presentation-view", "scene"]) == EXIT_USAGE
    assert "requires --presentation-out" in capsys.readouterr().err

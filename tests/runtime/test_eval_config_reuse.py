"""Evaluation restores the sensor block recorded by collection."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts.collect_args import build_parser as build_collect_parser
from scripts.collect_artifacts import _dataset_source
from scripts.eval_args import build_parser as build_eval_parser
from scripts.eval_provenance import checkpoint_provenance
from scripts.eval_scene import (
    _apply_checkpoint_provenance,
    _configure_regular_task,
)
from sensetwin.envs.cfg_sensors import SensorsCfg
from sensetwin.envs.cube_plate.cfg import CubePlateCfg
from sensetwin.sensors.config_snapshot import (
    restore_sensor_config,
    sensor_config_snapshot,
)
from sensetwin.sensors.presets import lab_real2sim_entries


def _sensors() -> SensorsCfg:
    return SensorsCfg(
        entries=lab_real2sim_entries(
            robot="franka_panda",
            renderer="newton_warp",
            width=32,
            height=24,
            include_tactile=False,
            include_audio=False,
        ),
        renderer="newton_warp",
        modalities=("rgb",),
        record_samples=True,
        force_observe=True,
    )


def _eval_args() -> SimpleNamespace:
    return SimpleNamespace(
        renderer="newton_warp",
        scenery="lab-real2sim",
        robot="franka_panda",
        depth_profile="clean",
        width=64,
        height=48,
        no_wrist=False,
        no_second_scene=False,
        no_tactile=False,
        no_audio=False,
        tactile_width=32,
        tactile_height=24,
        audio_renderer="worldsonus",
        audio_material="plastic_hard_2",
        audio_mechanism="impact",
        audio_prompt="smoke",
    )


def test_sensor_snapshot_round_trips_as_json() -> None:
    sensors = _sensors()

    snapshot = sensor_config_snapshot(sensors)
    restored = restore_sensor_config(
        json.loads(json.dumps(snapshot)),
        "test snapshot",
    )

    assert restored.names() == sensors.names()
    assert restored.views == ("scene", "wrist")
    assert restored.entry("scene").width == 32
    assert restored.entry("scene").height == 24
    assert restored.pad_entries() == ()
    assert restored.audio_entries() == ()


def test_collection_dataset_source_carries_sensor_snapshot() -> None:
    sensors = _sensors()
    setup = SimpleNamespace(
        args=SimpleNamespace(
            task="SenseTwin-CubePlate-v0",
            scenery="lab-real2sim",
            robot="franka_panda",
            renderer="newton_warp",
        ),
        cfg=SimpleNamespace(sensors=sensors),
        spec_hash="abc",
        state_groups=("policy",),
    )

    source = _dataset_source(setup)

    assert source["sensor_config"] == sensor_config_snapshot(sensors)


def test_eval_restores_checkpoint_sensors_over_cli_defaults() -> None:
    recorded = _sensors()
    cfg = CubePlateCfg()
    _configure_regular_task(_eval_args(), cfg, 1)
    assert cfg.sensors.entry("scene").width == 64
    assert cfg.sensors.pad_entries()

    provenance = {
        "robot": "franka_panda",
        "renderer": "newton_warp",
        "scenery": "lab-real2sim",
        "sensor_config": sensor_config_snapshot(recorded),
    }
    configured = _apply_checkpoint_provenance(cfg, provenance)

    assert configured.robot == "franka_panda"
    assert configured.sensors.entry("scene").width == 32
    assert configured.sensors.entry("scene").height == 24
    assert configured.sensors.pad_entries() == ()
    assert configured.sensors.audio_entries() == ()


def test_collect_and_eval_share_lab_sensor_defaults() -> None:
    collect = build_collect_parser().parse_args([])
    evaluate = build_eval_parser().parse_args(
        ["--checkpoint", "dummy.pt"]
    )

    for field in (
        "width",
        "height",
        "tactile_width",
        "tactile_height",
        "depth_profile",
        "audio_renderer",
        "audio_material",
        "audio_mechanism",
        "audio_prompt",
        "no_tactile",
        "no_audio",
        "no_wrist",
        "no_second_scene",
    ):
        assert getattr(evaluate, field) == getattr(collect, field)


def test_eval_forwards_audio_renderer_to_sensor_preset(monkeypatch) -> None:
    from sensetwin.sensors import presets

    calls = []

    def preset(**kwargs):
        calls.append(kwargs)
        return ()

    monkeypatch.setattr(presets, "lab_real2sim_entries", preset)
    args = _eval_args()
    args.audio_renderer = "pbr"

    _configure_regular_task(args, CubePlateCfg(), 1)

    assert calls[0]["audio_renderer"] == "pbr"


def test_checkpoint_provenance_reads_dataset_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sensetwin.learning import policies

    source = {"task_id": "SenseTwin-CubePlate-v0", "spec_hash": "abc"}
    monkeypatch.setattr(
        policies,
        "load_checkpoint",
        lambda _path: {"dataset": {"source": source}},
    )

    found = checkpoint_provenance(
        SimpleNamespace(checkpoint="policy.pt")
    )

    assert found == source


def test_checkpoint_provenance_reads_a_real_checkpoint(tmp_path) -> None:
    import torch

    source = {
        "task_id": "SenseTwin-CubePlate-v0",
        "sensor_config": sensor_config_snapshot(_sensors()),
    }
    checkpoint = tmp_path / "policy.pt"
    torch.save(
        {
            "format": "osl.policy.checkpoint.v1",
            "config": {},
            "normalizer": {},
            "weights": {},
            "dataset": {"source": source},
        },
        checkpoint,
    )

    found = checkpoint_provenance(
        SimpleNamespace(checkpoint=checkpoint)
    )

    assert found["task_id"] == source["task_id"]
    assert found["sensor_config"] == source["sensor_config"]

"""The benchmark render statement, mount layout and HDF5 render metadata."""

from __future__ import annotations

import json

import pytest

from scripts.bench import build_parser as build_bench_parser
from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench import collector
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_render import (
    BenchmarkRenderCfg,
    render_metadata,
)
from sensetwin.envs.sim2real_bench.collector_schema import (
    episode_meta,
    manifest,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


def test_render_cfg_defaults_and_observer_grid() -> None:
    cfg = BenchmarkRenderCfg()
    assert (cfg.dataset_width, cfg.dataset_height) == (320, 240)
    assert (cfg.presentation_width, cfg.presentation_height) == (640, 480)
    assert cfg.steps_per_frame() == 1
    assert cfg.observer_resolution() == (640, 480)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("presentation_width", 641),
        ("presentation_height", 0),
        ("dataset_width", -1),
        ("spp", 0),
        ("samples_per_iteration", 0),
        ("render_mode", "Raster"),
    ],
)
def test_render_cfg_refuses_invalid_statement(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        BenchmarkRenderCfg(**{field: value})


def test_render_cfg_steps_cover_the_sample_count() -> None:
    cfg = BenchmarkRenderCfg(spp=9, samples_per_iteration=4)
    assert cfg.steps_per_frame() == 3


def test_benchmark_cfg_keeps_dataset_and_presentation_grids() -> None:
    task = all_tasks()["tac_06_credit_card_pos"]
    cfg = benchmark_cfg(
        task,
        width=640,
        height=480,
        presentation_width=800,
        presentation_height=600,
    )
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    assert (mounts["scene"].width, mounts["scene"].height) == (640, 480)
    assert (mounts["wrist"].width, mounts["wrist"].height) == (640, 480)
    assert cfg.benchmark_render.dataset_width == 640
    assert cfg.benchmark_render.presentation_width == 800
    assert cfg.benchmark_render.presentation_height == 600


def test_render_metadata_records_both_channels() -> None:
    task = all_tasks()["tac_06_credit_card_pos"]
    cfg = benchmark_cfg(task, width=320, height=240)
    block = render_metadata(cfg, tactile_type="xense")
    assert block["dataset"]["width"] == 320
    assert block["dataset"]["cameras"]["scene"] == {
        "width": 320,
        "height": 240,
        "renderer": "ovrtx",
    }
    assert block["presentation"]["width"] == 640
    assert block["presentation"]["render_mode"] == "PathTracing"
    assert block["presentation"]["spp"] == 4
    assert block["tactile"]["type"] == "xense"
    assert block["tactile"]["resolution"] == [128, 128]


def test_hdf5_metadata_adds_render_without_changing_existing_keys() -> None:
    task = all_tasks()["tac_06_credit_card_pos"]
    render = {"dataset": {"width": 320, "height": 240}}
    document = manifest(task, "xense", 22, 8, 1, render=render)
    assert document["render"] == render
    assert document["robot"]["name"] == "franka_robotiq_xense"
    assert document["source"]["task_id"] == task.task_id
    meta = episode_meta(
        0,
        task,
        "xense",
        10,
        30,
        {},
        EpisodeSpec(seed=1),
        0,
        render=render,
    )
    assert meta["render"] == render
    assert meta["task"] == task.task_id
    json.dumps(document)
    json.dumps(meta)


def test_collector_builds_env_at_the_stated_dataset_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    class FakeEnv:
        def __init__(self, cfg: object) -> None:
            self.cfg = cfg
            captured["cfg"] = cfg

    monkeypatch.setattr(collector, "BenchmarkEnv", FakeEnv)
    task = all_tasks()["tac_06_credit_card_pos"]
    collector._build_env(
        task,
        0,
        headless=False,
        tactile_type="xense",
        tactile_res=128,
        record_tactile=False,
        camera_width=640,
        camera_height=480,
    )
    cfg = captured["cfg"]
    mounts = {mount.name: mount for mount in cfg.sensors.resolved_mounts()}
    assert (mounts["scene"].width, mounts["scene"].height) == (640, 480)
    assert cfg.benchmark_render.dataset_width == 640


def test_bench_cli_states_the_render_grids() -> None:
    parser = build_bench_parser()
    run = parser.parse_args(["run", "tac_06_credit_card_pos"])
    assert run.width is None
    assert run.height is None
    assert run.spp == 4
    assert run.render_mode == "PathTracing"
    assert run.denoise is True
    collect = parser.parse_args(
        ["collect", "tac_06_credit_card_pos", "--width", "640"]
    )
    assert collect.width == 640
    assert collect.height is None

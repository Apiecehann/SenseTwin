"""The benchmark render statement, mount layout and HDF5 render metadata."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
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
from sensetwin.envs.sim2real_bench.harness_montage import (
    compose_montage,
    montage_layout,
)
from sensetwin.envs.sim2real_bench.observer_product import (
    _build_layer,
    observer_product_paths,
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


def test_montage_layout_for_franka_and_aloha() -> None:
    franka = montage_layout(("scene", "wrist"), ("left", "right"), 640, 480)
    assert (franka.width, franka.height) == (1280, 960)
    assert (franka.columns, franka.rows) == (2, 2)
    aloha = montage_layout(
        ("scene", "wrist_left", "wrist_right"),
        ("screen_left_l", "screen_left_r", "screen_right_l", "screen_right_r"),
        640,
        480,
    )
    assert (aloha.width, aloha.height) == (2560, 960)
    assert (aloha.columns, aloha.rows) == (4, 2)
    no_tactile = montage_layout(("scene", "wrist"), (), 640, 480)
    assert (no_tactile.width, no_tactile.height) == (1280, 480)
    assert no_tactile.rows == 1


def test_montage_camera_frames_are_not_resized() -> None:
    layout = montage_layout(("scene",), (), 640, 480)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="montage tile"):
        compose_montage({"scene": frame}, None, layout)


def test_montage_keeps_tactile_aspect() -> None:
    layout = montage_layout(("scene",), ("left",), 640, 480)
    camera = np.full((480, 640, 3), 200, dtype=np.uint8)
    tactile = np.full((128, 128, 3), 255, dtype=np.uint8)
    frame = compose_montage(
        {"scene": camera},
        {"left": tactile},
        layout,
    )
    assert frame.shape == (960, 640, 3)
    # The pad is fitted to a 480-pixel square, so its bright centre is
    # surrounded by the montage background rather than stretched over 640 px.
    middle = frame[480 + 240, 320]
    assert int(middle.mean()) > 200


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


def test_observer_product_paths_and_layer() -> None:
    cfg = BenchmarkRenderCfg(
        presentation_width=640,
        presentation_height=480,
        spp=4,
        samples_per_iteration=4,
    )
    paths = observer_product_paths(("scene", "wrist"))
    assert paths == {
        "scene": "/SenseTwinObserver/scene",
        "wrist": "/SenseTwinObserver/wrist",
    }
    cameras = {
        "scene": "/World/envs/env_0/Camera_scene",
        "wrist": "/World/envs/env_0/Robot/Camera_wrist",
    }
    usd = _build_layer(paths, cameras, cfg)
    assert 'def RenderProduct "scene"' in usd
    assert 'def RenderProduct "wrist"' in usd
    assert 'omni:rtx:rendermode' in usd
    assert '"PathTracing"' in usd
    assert 'omni:rtx:pt:samplesPerPixel' in usd
    assert 'maxBounces' not in usd
    assert cameras["scene"] in usd
    assert 'defaultPrim = "SenseTwinObserver"' in usd


def test_observer_reader_refuses_a_non_ovrtx_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sensetwin.envs.sim2real_bench import harness_observer

    task = all_tasks()["tac_06_credit_card_pos"]
    cfg = benchmark_cfg(task)
    env = SimpleNamespace(cfg=cfg, scene={}, visual_tactile=None)
    monkeypatch.setattr(
        harness_observer,
        "stage_renderer",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(RuntimeError, match="OVRTX"):
        harness_observer.read_observer(
            env,
            SimpleNamespace(paths={}, cameras={}),
            cfg.benchmark_render,
        )


def test_observer_reattaches_once_per_export(monkeypatch):
    from sensetwin.envs.sim2real_bench import harness_observer as observer

    renderer = SimpleNamespace(export_epoch=1)
    sensors = SimpleNamespace(views=["scene"])
    env = SimpleNamespace(cfg=SimpleNamespace(sensors=sensors))
    products = SimpleNamespace(paths={"scene": "/product"})
    calls = []
    monkeypatch.setattr(observer, "stage_renderer", lambda *_: renderer)
    monkeypatch.setattr(
        observer, "attach_observer_products",
        lambda r, p: calls.append(r.export_epoch),
    )
    monkeypatch.setattr(observer, "render_observer", lambda *_: {})
    for epoch in (1, 1, 2, 2):
        renderer.export_epoch = epoch
        observer.read_observer(env, products, None)
    assert calls == [1, 2]

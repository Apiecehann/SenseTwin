"""Observer products, capture and presentation in Bench previews."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_render import BenchmarkRenderCfg
from sensetwin.envs.sim2real_bench.harness_montage import (
    compose_montage,
    montage_layout,
)
from sensetwin.envs.sim2real_bench.observer_product import (
    _build_layer,
    observer_product_paths,
)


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
    env = SimpleNamespace(cfg=SimpleNamespace(sensors=SimpleNamespace(views=["scene"])))
    products = SimpleNamespace(paths={"scene": "/product"})
    calls = []
    monkeypatch.setattr(observer, "stage_renderer", lambda *_: renderer)
    monkeypatch.setattr(observer, "attach_observer_products", lambda r, p: calls.append(r.export_epoch))
    monkeypatch.setattr(observer, "render_observer", lambda *_: {})
    for epoch in (1, 1, 2, 2):
        renderer.export_epoch = epoch
        observer.read_observer(env, products, None)
    assert calls == [1, 2]

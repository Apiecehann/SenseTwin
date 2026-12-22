"""Observer products, capture and presentation in Bench previews."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.harness_observer import (
    read_preview,
    save_initial,
    view_order,
    write_views,
)
from sensetwin.sensors.vision.camera import camera_entity_name
from sensetwin.envs.sim2real_bench.benchmark_render import BenchmarkRenderCfg
from sensetwin.envs.sim2real_bench.harness_montage import (
    compose_montage,
    montage_layout,
)
from sensetwin.envs.sim2real_bench.observer_product import (
    ObserverProducts,
    _build_layer,
    observer_product_paths,
)


def test_montage_layout_for_franka_and_aloha() -> None:
    franka = montage_layout(("scene", "wrist"), ("left", "right"), 640, 480)
    assert (franka.width, franka.height) == (1280, 960)
    assert (franka.columns, franka.rows) == (2, 2)
    aloha = montage_layout(
        ("scene", "wrist_left", "wrist_right"),
        (
            "screen_left_l", "screen_left_r",
            "screen_right_l", "screen_right_r",
        ),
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


class Scene(dict):
    def __init__(self, renderer, backend):
        cfg = SimpleNamespace(renderer_type=backend)
        camera = SimpleNamespace(cfg=SimpleNamespace(renderer_cfg=cfg))
        super().__init__({camera_entity_name("scene"): camera})
        context = SimpleNamespace(get_renderer=lambda _: renderer)
        self.sim = SimpleNamespace(render_context=context)


class Renderer:
    def __init__(self):
        self.export_epoch = 0
        self.native = self
        self.attachments = []
        self.targets = []

    def add_usd_reference_from_string(self, usd, scope):
        self.attachments.append(self.export_epoch)
        return len(self.attachments)

    def write_array_attribute(self, *, prim_paths, attribute_name, tensors):
        self.targets.append((prim_paths[0], attribute_name, tensors[0][0]))

    @contextmanager
    def preview_capture(self, attach, render_cfg):
        frames = {}
        yield frames
        frames.update(dict.fromkeys(attach(), render_cfg.steps_per_frame()))


def _environment(renderer, backend="ovrtx"):
    cfg = SimpleNamespace(
        sensors=SimpleNamespace(views=("scene",)),
        benchmark_render=BenchmarkRenderCfg(spp=8),
    )
    return SimpleNamespace(cfg=cfg, scene=Scene(renderer, backend))


def test_observer_reader_refuses_a_non_ovrtx_env():
    env = _environment(None, "newton_warp")
    with pytest.raises(RuntimeError, match="OVRTX"):
        read_preview(env, ObserverProducts("", {}, {}), {})


def test_observer_reattaches_once_per_export():
    renderer = Renderer()
    env = _environment(renderer)
    products = ObserverProducts("", {"scene": "/product"}, {"scene": "/cam"})
    for epoch in (1, 1, 2, 2):
        renderer.export_epoch = epoch
        sensed, frames = read_preview(env, products, {})
        assert sensed == {}
        assert frames == {"scene": 2}
    assert renderer.attachments == [1, 2]
    assert renderer.targets == [("/product", "camera", "/cam")] * 2


class Stream(list):
    def write(self, image):
        self.append(image)


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize(
    "order",
    [("scene", "wrist"), ("wrist_left", "scene", "wrist_right")],
)
def test_one_camera_sample_per_control_step(tmp_path, order, ready):
    products = SimpleNamespace(paths=observer_product_paths(order))
    assert view_order(products) == order
    state = SimpleNamespace(
        writer=Stream(),
        view_writers={view: Stream() for view in order},
        camera_strip=Stream(),
        ready_frames=None,
    )

    def frames(step):
        return {
            view: np.full((2, 2, 3), step * 10 + i, dtype=np.uint8)
            for i, view in enumerate(order)
        }

    if ready:
        state.ready_frames = frames(0)
        save_initial(state.ready_frames, order, tmp_path)
    write_views(state, frames(1))
    write_views(state, frames(2))
    first = 0 if ready else 10
    assert len(state.camera_strip) == 2
    assert state.camera_strip[0][0, ::2, 0].tolist() == list(
        range(first, first + len(order))
    )
    scene = state.view_writers["scene"]
    offset = order.index("scene")
    values = [img[0, 0, 0] for img in scene]
    assert values == [first + offset, first + 10 + offset]

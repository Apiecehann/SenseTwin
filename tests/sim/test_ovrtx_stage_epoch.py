"""The stage an OVRTX scene was exported from, and its reload window."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest


def _renderer() -> Any:
    from sensetwin.sim.backends import ovrtx_renderer

    renderer = ovrtx_renderer.MultiViewOVRTXRenderer.__new__(
        ovrtx_renderer.MultiViewOVRTXRenderer
    )
    renderer.cfg = SimpleNamespace(log_file_path="rtx.log")
    renderer._context_ready = True
    renderer._hold_depth = 0
    renderer._reload_depth = 0
    renderer._camera_names = {}
    renderer._stage = None
    renderer._export_epoch = 0
    return renderer


def test_prepare_stage_remembers_the_stage_and_counts_exports(
    monkeypatch: Any,
) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    renderer = _renderer()
    stage = SimpleNamespace(ExportToString=lambda: "")
    seen: list[tuple[Any, int]] = []
    monkeypatch.setattr(
        OVRTXRenderer,
        "prepare_stage",
        lambda _self, exported, count: seen.append((exported, count)),
    )
    monkeypatch.setattr(ovrtx_renderer, "hold_device", lambda: None)
    monkeypatch.setattr(ovrtx_renderer, "release_device", lambda: None)
    monkeypatch.setattr(
        ovrtx_renderer,
        "_drop_scene_partitions",
        lambda stage, count: seen.append("drop"),
    )

    renderer.prepare_stage(stage, 1)
    renderer.prepare_stage(stage, 1)

    assert seen == [(stage, 1), "drop", (stage, 1)]
    assert renderer.stage is stage
    assert renderer.export_epoch == 2


def test_a_second_export_drops_the_partition_tokens() -> None:
    from pxr import Sdf, Usd

    from sensetwin.sim.backends.ovrtx_renderer import _drop_scene_partitions

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/envs/env_0", "Xform")
    root.SetCustomDataByKey("marker", "kept")
    token = root.CreateAttribute(
        "primvars:omni:scenePartition", Sdf.ValueTypeNames.Token, True
    )
    token.Set("env_0")
    camera = stage.DefinePrim("/World/envs/env_0/Camera", "Camera")
    camera.CreateAttribute(
        "omni:scenePartition", Sdf.ValueTypeNames.Token, True
    )

    _drop_scene_partitions(stage, 2)

    assert not root.HasAttribute("primvars:omni:scenePartition")
    assert not camera.HasAttribute("omni:scenePartition")
    assert root.GetCustomDataByKey("marker") == "kept"


def test_prepare_stage_without_a_stage_publishes_nothing(
    monkeypatch: Any,
) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    renderer = _renderer()
    monkeypatch.setattr(
        OVRTXRenderer, "prepare_stage", lambda _self, s, n: None
    )
    monkeypatch.setattr(ovrtx_renderer, "hold_device", lambda: None)
    monkeypatch.setattr(ovrtx_renderer, "release_device", lambda: None)

    renderer.prepare_stage(None, 1)

    assert renderer.export_epoch == 0
    assert renderer._stage is None


def test_stage_before_the_first_export_is_the_session_stage(
    monkeypatch: Any,
) -> None:
    import isaaclab.sim.utils as sim_utils

    renderer = _renderer()
    current = SimpleNamespace(ExportToString=lambda: "")
    monkeypatch.setattr(sim_utils, "get_current_stage", lambda: current)

    assert renderer.stage is current

    published = SimpleNamespace(ExportToString=lambda: "")
    renderer._stage = published

    assert renderer.stage is published


def test_is_loaded_tracks_the_native_scene() -> None:
    renderer = _renderer()

    assert renderer.is_loaded is False

    renderer._initialized_scene = True

    assert renderer.is_loaded is True


def test_reload_window_ends_at_the_next_frame(monkeypatch: Any) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    calls: list[str] = []
    renderer = _renderer()
    monkeypatch.setattr(
        ovrtx_renderer, "hold_device", lambda: calls.append("hold")
    )
    monkeypatch.setattr(
        ovrtx_renderer, "release_device", lambda: calls.append("release")
    )
    monkeypatch.setattr(
        OVRTXRenderer,
        "render_batch",
        lambda _self, data: calls.append("frame"),
    )

    with renderer.reload_scope():
        assert renderer._hold_depth == 1

    renderer.render_batch([object()])

    assert calls == ["hold", "frame", "release"]
    assert renderer._hold_depth == 0


def test_close_inside_reload_keeps_the_window(monkeypatch: Any) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    calls: list[str] = []
    renderer = _renderer()
    monkeypatch.setattr(
        ovrtx_renderer, "hold_device", lambda: calls.append("hold")
    )
    monkeypatch.setattr(
        ovrtx_renderer, "release_device", lambda: calls.append("release")
    )
    monkeypatch.setattr(
        OVRTXRenderer,
        "close",
        lambda _self: calls.append("native-close"),
    )
    monkeypatch.setattr(
        OVRTXRenderer,
        "render_batch",
        lambda _self, data: calls.append("frame"),
    )

    with renderer.reload_scope():
        renderer.close()
        assert renderer._hold_depth == 1

    renderer.render_batch([object()])

    assert calls == ["hold", "native-close", "frame", "release"]
    assert renderer._hold_depth == 0


def test_reload_window_releases_when_the_rebuild_fails(
    monkeypatch: Any,
) -> None:
    from sensetwin.sim.backends import ovrtx_renderer

    calls: list[str] = []
    renderer = _renderer()
    monkeypatch.setattr(
        ovrtx_renderer, "hold_device", lambda: calls.append("hold")
    )
    monkeypatch.setattr(
        ovrtx_renderer, "release_device", lambda: calls.append("release")
    )

    with pytest.raises(RuntimeError, match="rebuild failed"):
        with renderer.reload_scope():
            raise RuntimeError("rebuild failed")

    assert calls == ["hold", "release"]
    assert renderer._hold_depth == 0


def test_nested_reload_and_ovstage_ordinal_survive_close(
    monkeypatch: Any,
) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    calls: list[str] = []
    renderer = _renderer()
    shared_stage = object()
    renderer.backend = SimpleNamespace(stage=shared_stage)
    renderer._current_ordinal = 5
    monkeypatch.setattr(
        ovrtx_renderer, "hold_device", lambda: calls.append("hold")
    )
    monkeypatch.setattr(
        ovrtx_renderer, "release_device", lambda: calls.append("release")
    )

    def native_close(self: Any) -> None:
        self._current_ordinal = 0
        calls.append("native-close")

    monkeypatch.setattr(OVRTXRenderer, "close", native_close)
    monkeypatch.setattr(
        OVRTXRenderer,
        "render_batch",
        lambda _self, data: calls.append("frame"),
    )

    with renderer.reload_scope():
        with renderer.reload_scope():
            renderer.close()
        assert renderer._hold_depth == 1
        assert renderer._current_ordinal == 5

    renderer.render_batch([object()])
    assert calls == ["hold", "native-close", "frame", "release"]
    assert renderer._hold_depth == 0


def test_two_reloads_detach_after_cleanup(monkeypatch: Any) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

    calls: list[str] = []
    renderer = _renderer()
    native = SimpleNamespace(detach_ovstage=lambda: calls.append("detach"))
    renderer.backend = SimpleNamespace(stage=object(), renderer=native)
    renderer._current_ordinal = 3
    renderer._reload_depth = 1
    data = SimpleNamespace(render_product_path="/Product")
    spec = SimpleNamespace(camera_prim_paths=["/Camera"])
    monkeypatch.setattr(
        OVRTXRenderer, "create_render_data", lambda _self, spec: data
    )

    def close(self: Any) -> None:
        calls.append("close")
        self._current_ordinal = 0

    monkeypatch.setattr(OVRTXRenderer, "close", close)
    for ordinal in (3, 4):
        renderer.create_render_data(spec)
        renderer._close_scene()
        assert renderer._current_ordinal == ordinal
        renderer._current_ordinal += 1
    renderer._close_scene()
    assert calls == ["close", "detach", "close", "detach", "close"]


@pytest.mark.parametrize("stage", [None, object()])
def test_partial_scene_close_skips_detach(
    stage: Any, monkeypatch: Any
) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

    renderer = _renderer()
    renderer.backend = SimpleNamespace(stage=stage)
    renderer._reload_depth = 1
    renderer._initialized_scene = True
    renderer._current_ordinal = 1
    monkeypatch.setattr(OVRTXRenderer, "close", lambda _self: None)
    renderer._close_scene()

"""Tests for the SenseTwin lifecycle adapter around native OVRTX rendering."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest


def test_ovrtx_config_selects_lifecycle_adapter() -> None:
    from sensetwin.sensors.vision.renderers import renderer_cfg_for
    from sensetwin.sim.backends.ovrtx_renderer import MultiViewOVRTXRenderer

    cfg = renderer_cfg_for("ovrtx")

    assert cfg.class_type is MultiViewOVRTXRenderer


def test_adapter_delegates_native_camera_batch(monkeypatch: Any) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    renderer = ovrtx_renderer.MultiViewOVRTXRenderer.__new__(
        ovrtx_renderer.MultiViewOVRTXRenderer
    )
    renderer._context_ready = True
    renderer._hold_depth = 1
    renderer._camera_names = {}
    render_data = [object(), object()]
    seen = []

    monkeypatch.setattr(
        OVRTXRenderer,
        "render_batch",
        lambda _self, data: seen.extend(data),
    )
    monkeypatch.setattr(ovrtx_renderer, "hold_device", lambda: None)
    monkeypatch.setattr(
        ovrtx_renderer,
        "release_device",
        lambda: seen.append("released"),
    )

    renderer.render_batch(render_data)

    assert seen == [*render_data, "released"]
    assert renderer._hold_depth == 0


def test_adapter_initializes_native_renderer_once(monkeypatch: Any) -> None:
    from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer
    from sensetwin.sim.backends import ovrtx_renderer

    renderer = ovrtx_renderer.MultiViewOVRTXRenderer.__new__(
        ovrtx_renderer.MultiViewOVRTXRenderer
    )
    renderer.cfg = SimpleNamespace(log_file_path="rtx.log")
    renderer._context_ready = False
    renderer._hold_depth = 0
    renderer._camera_names = {}
    renderer.backend = SimpleNamespace(
        renderer=SimpleNamespace(),
        close=lambda: None,
    )
    calls = []

    def initialize(instance, cfg):
        calls.append((instance, cfg))

    guard = SimpleNamespace(
        hold=lambda: calls.append("hold"),
        let_go=lambda: calls.append("release"),
    )
    monkeypatch.setattr(OVRTXRenderer, "__init__", initialize)
    monkeypatch.setattr(ovrtx_renderer, "hold_device", guard.hold)
    monkeypatch.setattr(ovrtx_renderer, "release_device", guard.let_go)

    renderer._ensure_context()
    renderer._ensure_context()

    assert calls[0] == "hold"
    assert calls[1] == (renderer, renderer.cfg)
    assert len(calls) == 2
    assert renderer.backend.renderer.__class__.__name__ == "_BoundedStep"
    assert renderer.backend._sensetwin_close_guarded is True


def test_bounded_step_forwards_ovstage_ordinal() -> None:
    from sensetwin.sim.backends.ovrtx_step import _BoundedStep

    calls = []

    class Pending:
        def fetch(self, timeout_ns):
            calls.append(("fetch", timeout_ns > 0))
            return {"product": object()}

    class Operation:
        def wait(self, timeout_ns):
            calls.append(("wait", timeout_ns > 0))
            return Pending()

    class Native:
        def step_async(self, render_products, delta_time, **kwargs):
            calls.append((render_products, delta_time, kwargs))
            return Operation()

    bounded = _BoundedStep(Native(), "rtx.log", {})

    result = bounded.step({"product"}, 0.01, ordinal=7)

    assert result.keys() == {"product"}
    assert calls[0] == ({"product"}, 0.01, {"ordinal": 7})


def test_close_before_first_render_releases_device(monkeypatch, tmp_path):
    from sensetwin.sim.backends import ovrtx_device, ovrtx_renderer

    lock = tmp_path / "device.lock"
    monkeypatch.setattr(ovrtx_device, "DEVICE_LOCK", lock)
    monkeypatch.setattr(ovrtx_device, "_DEVICE", ovrtx_device._DeviceGuard())
    renderer = ovrtx_renderer.MultiViewOVRTXRenderer(SimpleNamespace(log_file_path="rtx.log"))
    backend = SimpleNamespace(renderer=object(), close=lambda: None)
    monkeypatch.setattr(ovrtx_renderer.OVRTXRenderer, "__init__",
                        lambda self, cfg: setattr(self, "backend", backend))
    monkeypatch.setattr(ovrtx_renderer.OVRTXRenderer, "close", lambda self: None)

    renderer._ensure_context()
    assert lock.is_dir()
    renderer.close()
    assert renderer._hold_depth == 0
    assert not lock.exists()


def test_render_stall_is_a_recoverable_error(monkeypatch):
    from sensetwin.sim.backends import ovrtx_renderer

    renderer = ovrtx_renderer.MultiViewOVRTXRenderer(SimpleNamespace())
    def stalled(self, data):
        raise ovrtx_renderer._StepStalled("device timed out")

    monkeypatch.setattr(ovrtx_renderer.OVRTXRenderer, "render_batch", stalled)
    with pytest.raises(RuntimeError, match="device timed out"):
        renderer.render_batch([object()])


@pytest.mark.parametrize("spp", [0, 8])
def test_camera_quality_extends_only_the_registered_product(spp):
    from isaaclab_ov.renderers import ovrtx_renderer as upstream
    from pxr import Sdf, Usd
    from sensetwin.sim.backends.ovrtx_antialiasing import install_camera_dlaa, install_camera_path_tracing

    class ReferenceCaptured(Exception):
        pass

    layers = []

    def capture_reference(usd, scope):
        layer = Sdf.Layer.CreateAnonymous()
        layer.ImportFromString(usd)
        layers.append((scope, layer))
        raise ReferenceCaptured

    native = SimpleNamespace(
        open_usd_from_string=lambda _: None,
        add_usd_reference_from_string=capture_reference,
    )
    renderer = SimpleNamespace(
        cfg=SimpleNamespace(enable_shadows=False, temp_usd_dir=None),
        backend=SimpleNamespace(renderer=native),
        _render_product_paths=[], _warp_device=SimpleNamespace(ordinal=0),
    )
    source_builder = upstream.build_render_product_as_string
    if spp:
        install_camera_path_tracing(renderer, spp)
    else:
        install_camera_dlaa(renderer)
    spec = SimpleNamespace(
        cfg=SimpleNamespace(data_types=["rgb"], width=48, height=32, isp_cfg=None),
        num_instances=1, camera_prim_paths=["/World/envs/env_0/Camera"],
    )
    data = SimpleNamespace(render_scope_name="CameraTest", render_product_name="Product",
                           render_product_path="/CameraTest/Product")
    for output in ("rgb", "simple_shading_rgb"):
        renderer._exported_usd_string = "#usda 1.0"
        spec.cfg.data_types = [output]
        with pytest.raises(ReferenceCaptured):
            renderer._initialize_camera_render_data_from_spec_legacy(spec, data)
    assert upstream.build_render_product_as_string is source_builder
    assert [scope for scope, _ in layers] == ["/CameraTest"] * 2
    for index, (_, layer) in enumerate(layers):
        stage = Usd.Stage.Open(layer)
        product = stage.GetPrimAtPath(data.render_product_path)
        assert tuple(product.GetAttribute("resolution").Get()) == (48, 32)
        assert product.GetRelationship("camera").GetTargets() == [Sdf.Path(spec.camera_prim_paths[0])]
        if index == 0 and spp:
            assert product.GetAttribute("omni:rtx:rendermode").Get() == "PathTracing"
            assert product.GetAttribute("omni:rtx:pt:samplesPerPixel").Get() == spp
            assert product.GetAttribute("omni:rtx:pt:samplesPerIteration").Get() == spp
            assert product.GetAttribute("omni:rtx:pt:denoising:enabled").Get() is True
            assert product.GetAttribute("omni:rtx:pt:temporalAccumulation").Get() is False
        elif index == 0:
            assert product.GetAttribute("omni:rtx:post:dlss:execMode").Get() == "rtxaa"
            assert product.GetAttribute("omni:rtx:post:aa:op").Get() == "rtxaa"
            assert product.GetAttribute("omni:rtx:post:dlss:manualScaling").Get() == 1.0
        else:
            assert not product.HasAttribute("omni:rtx:post:dlss:execMode")
            assert not product.HasAttribute("omni:rtx:pt:samplesPerPixel")

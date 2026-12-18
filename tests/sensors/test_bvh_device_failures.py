"""Device BVH failures are explicit and never select the CPU reference."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.vision.bvh_depth import BvhDepthCaster
from sensetwin.sensors.vision.bvh_ray_cache import DeviceRayCache
from sensetwin.sensors.vision.lens import LensModel


def _lens() -> LensModel:
    return LensModel(
        mode="perspective", width=6, height=4,
        focal_length=18.0, horizontal_aperture=24.0,
    )


def _poses() -> np.ndarray:
    return np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], np.float32)


def _cache() -> DeviceRayCache:
    lens = _lens()
    origin, direction, inside = BvhDepthCaster()._camera_rays(lens)
    return DeviceRayCache.build(
        key=(), origin_cam=origin, direction_cam=direction, inside=inside,
        near_m=0.05, env_count=1, height=lens.height, width=lens.width,
        device="cpu",
    )


def _patch_setup(monkeypatch, caster) -> None:
    monkeypatch.setattr(caster, "_ensure_bvh", lambda *a, **k: None)
    monkeypatch.setattr(
        caster, "_ensure_visibility_and_static_mesh", lambda *a, **k: None,
    )


def test_device_failure_raises_context_without_cpu_fallback(
    monkeypatch,
) -> None:
    import sensetwin.sensors.vision.bvh_depth as bvh_module

    caster = BvhDepthCaster()
    model = SimpleNamespace(device="cuda:0")
    failure = RuntimeError("CUDA unavailable")

    def fail(*args, **kwargs):
        raise failure

    _patch_setup(monkeypatch, caster)
    monkeypatch.setattr(caster, "_device_rays", lambda *a: object())
    monkeypatch.setattr(bvh_module, "launch_pose_rays", fail)
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: pytest.fail())
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=model, state=object(),
                    use_usd_visuals=False)
    assert caught.value.__cause__ is failure
    assert "cuda:0" in str(caught.value)


def test_device_trace_does_not_fall_back_to_eager_intersection(
    monkeypatch,
) -> None:
    caster = BvhDepthCaster()
    model = SimpleNamespace(device="cpu")
    _patch_setup(monkeypatch, caster)
    monkeypatch.setattr(caster, "_device_rays", lambda *a: _cache())
    monkeypatch.setattr(
        "sensetwin.sensors.vision.bvh_depth.launch_pose_rays",
        lambda *a: None,
    )
    monkeypatch.setattr(caster, "_can_trace", lambda model: False)
    monkeypatch.setattr(
        caster, "_fallback_intersect", lambda *a: pytest.fail(),
    )
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=model, state=object(),
                    use_usd_visuals=False)
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert "visibility-filtered BVH" in str(caught.value.__cause__)


def test_device_setup_oom_raises_context_without_cpu_fallback(
    monkeypatch,
) -> None:
    caster = BvhDepthCaster()
    model = SimpleNamespace(device="cuda:0")
    failure = MemoryError("CUDA out of memory")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(caster, "_ensure_bvh", lambda *a, **k: None)
    monkeypatch.setattr(
        caster, "_ensure_visibility_and_static_mesh", fail,
    )
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: pytest.fail())
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=model, state=object(),
                    use_usd_visuals=False)
    assert caught.value.__cause__ is failure


def test_device_usd_preparation_failure_is_not_swallowed(monkeypatch) -> None:
    caster = BvhDepthCaster()
    failure = RuntimeError("USD traversal failed")

    def fail(*args, **kwargs):
        raise failure

    model = SimpleNamespace(
        device="cpu", shape_body=SimpleNamespace(shape=(0,)),
        shape_label=[], body_label=[],
    )
    stage = SimpleNamespace(GetPrimAtPath=fail)
    monkeypatch.setattr(caster, "_ensure_bvh", lambda *a, **k: None)
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: pytest.fail())
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=model, state=object(), stage=stage)
    assert caught.value.__cause__ is failure


def test_cpu_reference_requires_explicit_opt_out(monkeypatch) -> None:
    caster = BvhDepthCaster()
    model = SimpleNamespace(device="cpu")
    _patch_setup(monkeypatch, caster)
    monkeypatch.setattr(caster, "_cast_device", lambda *a: "device")
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: "cpu")
    default = caster.cast(_lens(), _poses(), model=model, state=object(),
                          use_usd_visuals=False)
    reference = caster.cast(_lens(), _poses(), model=model, state=object(),
                            use_usd_visuals=False, use_device_rays=False)
    assert default == "device"
    assert reference == "cpu"

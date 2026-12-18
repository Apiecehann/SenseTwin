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
    monkeypatch.setattr(caster, "_device_rays", lambda *a: _cache())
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
    model = SimpleNamespace(device="cuda:0")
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
        device="cuda:0", shape_body=SimpleNamespace(shape=(0,)),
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
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=model, state=object(),
                    use_usd_visuals=False)
    assert "require an accelerator" in str(caught.value.__cause__)
    reference = caster.cast(_lens(), _poses(), model=model, state=object(),
                            use_usd_visuals=False, use_device_rays=False)
    assert reference == "cpu"


def test_device_stage_is_required_when_usd_visuals_are_enabled(
    monkeypatch,
) -> None:
    caster = BvhDepthCaster()
    monkeypatch.setattr(caster, "_require_accelerator", lambda model: None)
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: pytest.fail())
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=SimpleNamespace(device="cuda:0"),
                    state=object())
    assert "live USD stage" in str(caught.value.__cause__)


def test_device_static_mesh_missing_arrays_is_rejected(monkeypatch) -> None:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Mesh.Define(stage, "/World/envs/env_0/Scenery")
    model = SimpleNamespace(
        device="cpu", shape_body=SimpleNamespace(shape=(0,)),
        shape_label=[], body_label=[],
    )
    caster = BvhDepthCaster()
    monkeypatch.setattr(caster, "_ensure_bvh", lambda *a, **k: None)
    with pytest.raises(ValueError, match="no points or face arrays"):
        caster._ensure_visibility_and_static_mesh(
            model, stage, num_envs=1, strict=True,
        )


@pytest.mark.parametrize("missing", ["_env_static_mesh_ids_wp",
                                     "_env_origins_wp"])
def test_device_static_scene_arrays_are_required(missing) -> None:
    caster = BvhDepthCaster()
    setattr(caster, missing, None)
    with pytest.raises(RuntimeError, match="missing"):
        caster._trace_env_arrays(1, "cpu", strict=True)


@pytest.mark.parametrize("stage", ["cache", "stream", "trace", "readback"])
def test_device_operation_failures_never_select_legacy(
    monkeypatch, stage,
) -> None:
    import sensetwin.sensors.vision.bvh_depth as bvh_module

    caster = BvhDepthCaster()
    failure = RuntimeError(f"{stage} failed")
    launch_pose_rays = bvh_module.launch_pose_rays
    _patch_setup(monkeypatch, caster)
    monkeypatch.setattr(caster, "_require_accelerator", lambda model: None)
    monkeypatch.setattr(caster, "_device_rays", lambda *a: _cache())
    monkeypatch.setattr(caster, "_cast_legacy", lambda *a: pytest.fail())
    monkeypatch.setattr(bvh_module, "launch_pose_rays", lambda *a: None)
    monkeypatch.setattr(caster, "_trace", lambda *a, **k: None)
    monkeypatch.setattr(bvh_module, "launch_depth_epilogue",
                        lambda *a: None)
    monkeypatch.setattr(bvh_module, "download_depth", lambda *a: None)

    def fail(*args, **kwargs):
        raise failure

    if stage == "cache":
        monkeypatch.setattr(caster, "_device_rays", fail)
    elif stage == "stream":
        monkeypatch.setattr(bvh_module, "launch_pose_rays", launch_pose_rays)
        monkeypatch.setattr(
            "sensetwin.sensors.vision.bvh_ray_cache.ray_stream", fail,
        )
    elif stage == "trace":
        monkeypatch.setattr(caster, "_trace", fail)
    else:
        monkeypatch.setattr(bvh_module, "download_depth", fail)
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=SimpleNamespace(device="cuda:0"),
                    state=object(), use_usd_visuals=False)
    assert caught.value.__cause__ is failure


def test_incomplete_device_cache_is_rejected_before_launch(monkeypatch) -> None:
    import sensetwin.sensors.vision.bvh_depth as bvh_module

    caster = BvhDepthCaster()
    cache = _cache()
    cache.distance = None
    _patch_setup(monkeypatch, caster)
    monkeypatch.setattr(caster, "_require_accelerator", lambda model: None)
    monkeypatch.setattr(caster, "_device_rays", lambda *a: cache)
    monkeypatch.setattr(
        bvh_module, "launch_pose_rays",
        lambda *a: pytest.fail("launched invalid cache"),
    )
    with pytest.raises(RuntimeError, match="Device ray path failed") as caught:
        caster.cast(_lens(), _poses(), model=SimpleNamespace(device="cuda:0"),
                    state=object(), use_usd_visuals=False)
    assert "invalid distance" in str(caught.value.__cause__)

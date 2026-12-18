"""Tests for Taxim grouping, ordering, and cached environment selection."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]


def _module():
    path = ROOT / "sensetwin/sensors/tactile/taxim_batch.py"
    spec = importlib.util.spec_from_file_location("_taxim_batch", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cached_environments_are_not_rendered() -> None:
    batch = _module()
    missing = batch.uncached_envs(
        (0, 1, 0, 2),
        step_key=7,
        cache_steps={0: 7, 1: 6, 2: 7},
        cache={0: object(), 1: object(), 2: object()},
    )
    assert missing == (1,)


def test_compatible_flows_use_one_render_batch() -> None:
    batch = _module()

    class Taxim:
        default_marker_grid = (2, 2)

        def __init__(self) -> None:
            self.calls: list[int] = []

        def render_batch(
            self,
            depths: np.ndarray,
            *,
            draw_markers: bool,
            pre_deformed: bool,
            explicit_marker_flow_mm: np.ndarray | None,
            return_deformed: bool,
        ) -> tuple[np.ndarray, None, np.ndarray]:
            assert draw_markers is True
            assert pre_deformed is True
            assert return_deformed is True
            self.calls.append(len(depths))
            rgb = np.arange(
                len(depths) * 2 * 3 * 3,
                dtype=np.uint8,
            ).reshape(len(depths), 2, 3, 3)
            return rgb, None, explicit_marker_flow_mm

    taxim = Taxim()
    depths = [
        np.full((2, 3), index, dtype=np.float32)
        for index in range(4)
    ]
    flows = [
        np.full((2, 2, 2), index, dtype=np.float32)
        for index in range(4)
    ]

    rgb, rendered_flow = batch.render_batches(
        taxim,
        depths,
        flows,
        pre_deformed=True,
    )

    assert taxim.calls == [4]
    assert len(rgb) == 4
    assert tuple(item[0, 0, 0] for item in rendered_flow) == (
        0.0,
        1.0,
        2.0,
        3.0,
    )


def test_incompatible_flows_are_grouped_without_reordering() -> None:
    batch = _module()

    class Taxim:
        default_marker_grid = (2, 2)

        def __init__(self) -> None:
            self.calls: list[tuple[int, ...]] = []

        def render_batch(
            self,
            depths: np.ndarray,
            *,
            draw_markers: bool,
            pre_deformed: bool,
            explicit_marker_flow_mm: np.ndarray | None,
            return_deformed: bool,
        ):
            assert return_deformed is True
            self.calls.append(tuple(depths.shape))
            count = len(depths)
            rgb = np.zeros((count, 2, 3, 3), dtype=np.uint8)
            flow = (
                explicit_marker_flow_mm
                if explicit_marker_flow_mm is not None
                else np.zeros((count, 1, 3, 2), dtype=np.float32)
            )
            return rgb, None, flow

    taxim = Taxim()
    depths = [np.ones((2, 3), dtype=np.float32)] * 3
    flows = [
        np.zeros((2, 2, 2), dtype=np.float32),
        np.ones((1, 3, 2), dtype=np.float32),
        np.full((2, 2, 2), 2, dtype=np.float32),
    ]
    _, rendered_flow = batch.render_batches(
        taxim,
        depths,
        flows,
        pre_deformed=False,
    )

    assert taxim.calls == [(2, 2, 3), (1, 2, 3)]
    assert rendered_flow[0][0, 0, 0] == 0
    assert rendered_flow[2][0, 0, 0] == 2


def test_missing_taxim_requires_explicit_reference_mode() -> None:
    batch = _module()
    from sensetwin.sensors.tactile.taxim_optical import TaximCalibrationError

    depth = np.linspace(0.0, 2.0, 12, dtype=np.float32).reshape(3, 4)
    flow = np.ones((2, 2, 2), dtype=np.float32)

    with pytest.raises(TaximCalibrationError, match="requires a calibrated"):
        batch.render_batches(
            None,
            [depth, depth],
            [flow, flow],
            pre_deformed=False,
        )

    rgb_batch, flow_batch = batch.render_batches(
        None,
        [depth, depth],
        [flow, flow],
        pre_deformed=False,
        allow_reference_rgb=True,
    )
    rgb_one, flow_one = batch.render_batches(
        None,
        [depth],
        [flow],
        pre_deformed=False,
        allow_reference_rgb=True,
    )

    assert np.array_equal(rgb_batch[0], rgb_one[0])
    assert np.array_equal(rgb_batch[1], rgb_one[0])
    assert np.array_equal(flow_batch[0], flow_one[0])


def test_taxim_render_failure_propagates_without_reference_rgb() -> None:
    batch = _module()
    failure = RuntimeError("CUDA out of memory")

    class BrokenTaxim:
        default_marker_grid = (1, 1)

        def render_batch(self, *args, **kwargs):
            raise failure

    with pytest.raises(RuntimeError) as caught:
        batch.render_batches(
            BrokenTaxim(),
            [np.ones((2, 3), dtype=np.float32)],
            [np.zeros((1, 1, 2), dtype=np.float32)],
            pre_deformed=True,
        )
    assert caught.value is failure


def test_taxim_output_shape_failure_is_not_accepted() -> None:
    batch = _module()

    class WrongShapeTaxim:
        default_marker_grid = (1, 1)

        def render_batch(self, depths, **kwargs):
            return (
                np.zeros((len(depths), 2, 3), dtype=np.uint8),
                None,
                np.zeros((len(depths), 1, 1, 2), dtype=np.float32),
            )

    with pytest.raises(ValueError, match="RGB batch shape"):
        batch.render_batches(
            WrongShapeTaxim(),
            [np.ones((2, 3), dtype=np.float32)],
            [np.zeros((1, 1, 2), dtype=np.float32)],
            pre_deformed=True,
        )


def test_missing_taxim_calibration_raises_calibration_error(
    tmp_path, monkeypatch
) -> None:
    from sensetwin.sensors.tactile import taxim_optical

    taxim_optical.get_cached_taxim_model.cache_clear()
    monkeypatch.setattr(
        taxim_optical,
        "default_gelsight_calib_dir",
        lambda: tmp_path,
    )

    with pytest.raises(
        taxim_optical.TaximCalibrationError, match="polycalib.npz"
    ):
        taxim_optical.get_cached_taxim_model()


def test_taxim_model_missing_params_raises_calibration_error(tmp_path) -> None:
    from sensetwin.sensors.tactile.taxim_optical import TaximOpticalModel

    (tmp_path / "polycalib.npz").touch()
    (tmp_path / "gelmap.npy").touch()

    with pytest.raises(
        RuntimeError, match="params.json.*not found"
    ):
        TaximOpticalModel(tmp_path, device="cpu")


def test_taxim_physical_grid_shape_failure_is_calibration_error(
    tmp_path,
) -> None:
    from sensetwin.sensors.tactile.taxim_optical import TaximOpticalModel

    np.save(tmp_path / "physical_grid_20x11_xy.npy", np.zeros((2, 2)))
    model = object.__new__(TaximOpticalModel)
    model.calib_dir = tmp_path
    model.calib_w = 640
    model.calib_h = 480
    model.device = "cpu"
    model.default_marker_grid = (7, 9)
    model._physical_grid_norm_xy = None

    with pytest.raises(RuntimeError, match="must have shape"):
        model._load_physical_grid()


def test_taxim_never_replaces_requested_cuda_with_cpu(monkeypatch) -> None:
    from sensetwin.sensors.tactile import taxim_optical

    monkeypatch.setattr(taxim_optical.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        taxim_optical._resolve_device("cuda:0")


def test_malformed_optional_taxim_calibration_keeps_cause(tmp_path) -> None:
    from sensetwin.sensors.tactile import taxim_optical

    path = tmp_path / "marker_calib.json"
    path.write_text("{", encoding="utf-8")

    with pytest.raises(
        taxim_optical.TaximCalibrationError, match="marker calibration"
    ) as caught:
        taxim_optical._optional_json(path, "marker")
    assert isinstance(caught.value.__cause__, ValueError)


def test_return_deformed_is_forwarded_without_changing_rgb_or_flow() -> None:
    batch = _module()

    class Taxim:
        default_marker_grid = (1, 1)

        def render_batch(self, depths, *, return_deformed, **kwargs):
            rgb = np.full((1, 2, 3, 3), 9, dtype=np.uint8)
            flow = np.full((1, 1, 1, 2), 4.0, dtype=np.float32)
            deformed = depths if return_deformed else None
            return rgb, deformed, flow

    taxim = Taxim()
    depth = np.ones((1, 2, 3), dtype=np.float32)
    flow = np.zeros((1, 1, 1, 2), dtype=np.float32)
    deferred = batch._render_group(
        taxim, depth, flow,
        pre_deformed=True, return_deformed=False,
    )
    default = batch._render_group(
        taxim, depth, flow,
        pre_deformed=True, return_deformed=True,
    )

    np.testing.assert_array_equal(deferred[0], default[0])
    np.testing.assert_array_equal(deferred[1], default[1])


def test_taxim_cache_distinguishes_deformed_download_modes() -> None:
    batch = _module()
    cache = {0: object()}
    assert batch.uncached_envs(
        (0,), 7, {0: 7}, cache, {0: False}, False
    ) == ()
    assert batch.uncached_envs(
        (0,), 7, {0: 7}, cache, {0: False}, True
    ) == (0,)


def test_collection_read_explicitly_declines_deformed_indent() -> None:
    from sensetwin.envs.sensed import read_sensed

    calls = []

    def read(env, *, return_deformed=True):
        calls.append(return_deformed)
        return SimpleNamespace(
            frame=SimpleNamespace(rgb=np.zeros((1, 1, 3), np.uint8)),
            diagnostics=SimpleNamespace(depth_m=np.zeros((1, 1))),
        )

    sensor = SimpleNamespace(
        cfg=SimpleNamespace(optical_backend="taxim"),
        read=read, pose_w=lambda: np.zeros((1, 7), np.float32),
    )
    env = SimpleNamespace(
        num_envs=1, scene={"tactile_pad_left": sensor},
        sim=SimpleNamespace(get_physics_step_count=lambda: 1),
        cfg=SimpleNamespace(
            sim=SimpleNamespace(dt=0.1),
            sensors=SimpleNamespace(resolved_mounts=lambda: ()),
        ),
    )
    specs = {
        "tactile:pad_left": {
            "modality": "tactile_rgb", "source": "pad_left"
        }
    }

    read_sensed(env, specs, return_deformed=False)
    read_sensed(env, specs)

    assert calls == [False, True]

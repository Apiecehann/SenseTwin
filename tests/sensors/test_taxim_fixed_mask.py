"""CPU equivalence, device-only control flow and scratch reuse for Taxim."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sensetwin.sensors.tactile.tactile import TactileSensor
from sensetwin.sensors.tactile.taxim_optical import (
    TaximOpticalModel, default_xense_calib_dir,
)


def _model():
    calib = default_xense_calib_dir("OG000846")
    if not (calib / "polycalib.npz").is_file():
        pytest.skip("XenseWS calibration not present")
    return TaximOpticalModel(calib, use_clean_bg=True, device="cpu")


class _ForbidHostSelection(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        forbidden = {
            torch.ops.aten._local_scalar_dense.default,
            torch.ops.aten.nonzero.default,
            torch.ops.aten.masked_select.default,
            torch.ops.aten.index_put_.default,
        }
        assert func not in forbidden, f"host/boolean selection: {func}"
        return func(*args, **(kwargs or {}))


def test_normal_direction_uses_fixed_mask_without_indexing() -> None:
    model = _model()
    height = torch.tensor([
        [[0.0, 0.0, 0.0], [1.0, -1.0, 2.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ])
    top, bot = height[:, :-2, 1:-1], height[:, 2:, 1:-1]
    left, right = height[:, 1:-1, :-2], height[:, 1:-1, 2:]
    dx = (bot - top) * 0.5 * (height.shape[-2] / model.calib_h)
    dy = (right - left) * 0.5 * (height.shape[-1] / model.calib_w)
    magnitude = torch.sqrt(dx.square() + dy.square())
    valid = magnitude > 1e-8
    safe = torch.where(valid, magnitude, torch.ones_like(magnitude))
    expected = torch.where(
        valid, torch.atan2(dx / safe, dy / safe), torch.zeros_like(dx),
    )
    expected = torch.nn.functional.pad(
        expected, (1, 1, 1, 1), mode="replicate",
    )
    with _ForbidHostSelection():
        _mag, actual = model._generate_normals(height)
    torch.testing.assert_close(actual, expected)


def test_mixed_contact_batch_matches_individual_renders() -> None:
    model = _model()
    height, width = 16, 12
    yy, xx = np.mgrid[:height, :width]
    pressed = np.clip(
        0.8 - np.sqrt((xx - 6.0) ** 2 + (yy - 8.0) ** 2) * 0.1,
        0.0, 0.8,
    ).astype(np.float32)
    depth = np.stack((np.zeros_like(pressed), pressed))
    flow = np.full((2, 20, 11, 2), 0.12, np.float32)
    with _ForbidHostSelection():
        batched = model.render_batch(
            depth, pre_deformed=False, explicit_marker_flow_mm=flow,
        )
    for index in range(2):
        single = model.render_batch(
            depth[index:index + 1], pre_deformed=False,
            explicit_marker_flow_mm=flow[index:index + 1],
        )
        np.testing.assert_array_equal(batched[0][index], single[0][0])
        np.testing.assert_allclose(batched[1][index], single[1][0], atol=1e-6)
        np.testing.assert_allclose(batched[2][index], single[2][0], atol=1e-6)


def test_fem_flow_keeps_185_factor_and_bulge() -> None:
    model = SimpleNamespace(
        k_normal=0.55, device=torch.device("cpu"),
    )
    from sensetwin.sensors.tactile.taxim_render import explicit_flow

    slope_x = torch.full((1, 2, 2), 0.25)
    slope_y = torch.full((1, 2, 2), -0.5)
    flow = torch.full((1, 2, 2, 2), 0.2)
    iy = torch.tensor([[0, 1], [0, 1]])
    ix = torch.tensor([[0, 1], [0, 1]])
    du, dv = explicit_flow(
        flow, slope_x, slope_y, iy, ix,
        model=model, batch=1, pre_deformed=False,
    )
    expected_du = 1.85 * 0.2 - 0.25 * (0.72 * 0.55)
    expected_dv = 1.85 * 0.2 + 0.5 * (0.72 * 0.55)
    torch.testing.assert_close(du, torch.full_like(du, expected_du))
    torch.testing.assert_close(dv, torch.full_like(dv, expected_dv))
    pre_du, pre_dv = explicit_flow(
        flow, slope_x, slope_y, iy, ix,
        model=model, batch=1, pre_deformed=True,
    )
    torch.testing.assert_close(pre_du, flow[..., 0])
    torch.testing.assert_close(pre_dv, flow[..., 1])


def test_shape_workspace_buffers_are_reused() -> None:
    model = _model()
    depth = np.zeros((2, 16, 12), np.float32)
    model.render_batch(depth, draw_markers=True)
    workspace = model._scratch_cache[(2, 16, 12, 20, 11)]
    pointers = [tensor.data_ptr() for tensor in vars(workspace).values()
                if isinstance(tensor, torch.Tensor)]
    model.render_batch(depth, draw_markers=True)
    repeated = model._scratch_cache[(2, 16, 12, 20, 11)]
    assert repeated is workspace
    repeated_pointers = [
        tensor.data_ptr() for tensor in vars(workspace).values()
        if isinstance(tensor, torch.Tensor)
    ]
    assert pointers == repeated_pointers
    assert len(model._scratch_cache) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_render_matches_cpu_reference() -> None:
    cpu = _model()
    calib = default_xense_calib_dir("OG000846")
    cuda = TaximOpticalModel(calib, use_clean_bg=True, device="cuda:0")
    depth = np.zeros((2, 16, 12), np.float32)
    depth[1, 5:11, 3:9] = 0.6
    flow = np.full((2, 20, 11, 2), 0.1, np.float32)
    expected = cpu.render_batch(
        depth, pre_deformed=False, explicit_marker_flow_mm=flow,
    )
    actual = cuda.render_batch(
        depth, pre_deformed=False, explicit_marker_flow_mm=flow,
    )
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], atol=2e-5)
    np.testing.assert_allclose(actual[2], expected[2], atol=2e-5)


def test_multi_environment_accessors_use_one_batch_call() -> None:
    calls = []
    results = (
        (np.full((2, 3, 3), 1, np.uint8), np.full((2, 3), 0.1), None),
        (np.full((2, 3, 3), 2, np.uint8), np.full((2, 3), 0.2), None),
    )
    sensor = SimpleNamespace(
        cfg=SimpleNamespace(optical_backend="taxim"), num_instances=2,
        _taxim_render_envs=lambda ids: calls.append(tuple(ids)) or results,
        _uses_taxim_batch=lambda: True,
    )
    assert TactileSensor.rgb_batch(sensor).shape == (2, 2, 3, 3)
    assert TactileSensor.depth_batch(sensor)[1, 0, 0] == pytest.approx(0.2)
    assert calls == [(0, 1), (0, 1)]
    sensor.num_instances = 1
    assert not TactileSensor._uses_taxim_batch(sensor)


def test_environment_batch_restores_requested_order() -> None:
    calls = []
    cached = (np.zeros((1, 1, 3), np.uint8), None, None)
    rendered = {
        0: (np.ones((1, 1, 3), np.uint8), None, None),
        1: (np.full((1, 1, 3), 2, np.uint8), None, None),
    }

    def render_missing(ids, step, return_deformed):
        calls.append((ids, step, return_deformed))
        return rendered

    sensor = SimpleNamespace(
        _current_step_key=lambda: 9,
        _taxim_cache_step={2: 9}, _taxim_cache={2: cached},
        _taxim_cache_deformed={2: True},
        _render_missing_taxim=render_missing,
    )
    result = TactileSensor._taxim_render_envs(
        sensor, (2, 0, 2, 1), return_deformed=True,
    )
    assert calls == [((0, 1), 9, True)]
    assert result[0] is cached
    assert result[1] is rendered[0] and result[2] is rendered[1]

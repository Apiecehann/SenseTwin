"""Tests for Taxim grouping, ordering, and cached environment selection."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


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
        ) -> tuple[np.ndarray, None, np.ndarray]:
            assert draw_markers is True
            assert pre_deformed is True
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
        ):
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


def test_fallback_batch_matches_one_environment_render() -> None:
    batch = _module()
    depth = np.linspace(0.0, 2.0, 12, dtype=np.float32).reshape(3, 4)
    flow = np.ones((2, 2, 2), dtype=np.float32)

    rgb_batch, flow_batch = batch.render_batches(
        None,
        [depth, depth],
        [flow, flow],
        pre_deformed=False,
    )
    rgb_one, flow_one = batch.render_batches(
        None,
        [depth],
        [flow],
        pre_deformed=False,
    )

    assert np.array_equal(rgb_batch[0], rgb_one[0])
    assert np.array_equal(rgb_batch[1], rgb_one[0])
    assert np.array_equal(flow_batch[0], flow_one[0])

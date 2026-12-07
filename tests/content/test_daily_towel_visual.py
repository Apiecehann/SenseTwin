"""The free towel visual: authored into the live stage, rebound per export."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

FRONT = "/World/Towel/Front"


class _Towel:
    def __init__(
        self,
        stage: Any,
        cfg: Any,
        points: Any,
        triangles: Any,
        out: Any,
        root: str = "/World",
    ) -> None:
        self.stage = stage
        self.cfg = cfg
        self.updates: list[tuple[str, str, Any]] = []
        self.bindings: list[Any] = []
        self.binds = 0
        self.closed = 0

    def update(self, points: Any) -> None:
        self.updates = [(FRONT, "points", np.asarray(points, np.float32))]

    def bind(self, native: Any) -> None:
        self.binds += 1
        self.native = native
        self.bindings = ["binding"]

    def close(self) -> None:
        self.closed += 1
        self.bindings = []


def _stage() -> Any:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/Robot")
    UsdGeom.Mesh.Define(stage, FRONT)
    return stage


def _env(num_envs: int = 1) -> Any:
    return SimpleNamespace(
        num_envs=num_envs,
        cfg=SimpleNamespace(cloth_grid_size=33),
        device="cuda:0",
    )


def _visual(
    monkeypatch: Any,
    *,
    num_envs: int = 1,
    loaded: bool = True,
) -> tuple[Any, Any, np.ndarray]:
    import sensetwin.content.daily_towel_visual as module

    monkeypatch.setattr(module, "TowelVisual", _Towel)
    stage = _stage()
    renderer = SimpleNamespace(
        stage=stage,
        export_epoch=0,
        is_loaded=loaded,
        native=object(),
    )
    points = np.zeros((33 * 33, 3), np.float32)
    visual = module.DailyTowelVisual(
        _env(num_envs), renderer, points, np.zeros((1, 3), np.int32)
    )
    return visual, renderer, points


def test_the_towel_is_authored_into_the_live_stage(monkeypatch: Any) -> None:
    visual, renderer, _ = _visual(monkeypatch)

    assert visual.stage is renderer.stage
    assert visual.visual.stage is renderer.stage


def test_one_binding_serves_every_frame_of_an_export(
    monkeypatch: Any,
) -> None:
    visual, renderer, points = _visual(monkeypatch)

    visual.update(points)
    visual.update(points + np.float32(1.0))

    assert visual.visual.binds == 1
    assert renderer.export_epoch == 0


def test_the_stage_keeps_the_current_cloth_shape(monkeypatch: Any) -> None:
    visual, renderer, points = _visual(monkeypatch)
    moved = points + np.float32(2.0)

    visual.update(moved)

    stored = renderer.stage.GetPrimAtPath(FRONT).GetAttribute("points").Get()
    assert np.allclose(np.array(stored), moved)


def test_a_new_export_rebinds_on_the_rebuilt_scene(monkeypatch: Any) -> None:
    visual, renderer, points = _visual(monkeypatch)
    visual.update(points)

    renderer.export_epoch = 1
    visual.update(points)

    assert visual.visual.binds == 2
    assert visual.bound_epoch == 1


def test_a_second_environment_is_refused(monkeypatch: Any) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        _visual(monkeypatch, num_envs=2)


def test_close_unbinds_the_binding_it_still_owns(monkeypatch: Any) -> None:
    visual, _, points = _visual(monkeypatch)
    visual.update(points)

    visual.close()

    assert visual.visual.closed == 1
    assert visual.bound_epoch is None


def test_close_after_a_rebuild_drops_the_dead_binding(
    monkeypatch: Any,
) -> None:
    visual, renderer, points = _visual(monkeypatch)
    visual.update(points)

    renderer.export_epoch = 1
    visual.close()

    assert visual.visual.closed == 0
    assert visual.visual.bindings == []

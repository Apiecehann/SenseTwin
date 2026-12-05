"""The deformable particle mesh: authored once, bound once per export."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

PATH = "/World/envs/env_0/AudioDeformable"


class _Binding:
    def __init__(self, name: str) -> None:
        self.name = name
        self.writes: list[Any] = []
        self.unbound = False

    def write(self, values: list[Any]) -> None:
        self.writes.append(values[0])

    def unbind(self) -> None:
        self.unbound = True


class _Native:
    def __init__(self, present: bool = True) -> None:
        self.present = present
        self.bound: list[tuple[str, str]] = []
        self.bindings: list[_Binding] = []

    def bind_array_attribute(
        self,
        paths: list[str],
        name: str,
        dtype: Any = None,
        shape: Any = None,
    ) -> _Binding | None:
        if not self.present:
            return None
        self.bound.append((paths[0], name))
        binding = _Binding(name)
        self.bindings.append(binding)
        return binding


class _Renderer:
    def __init__(self, stage: Any, present: bool = True) -> None:
        self.stage = stage
        self.export_epoch = 0
        self.is_loaded = True
        self.native = _Native(present)


def _geometry() -> tuple[np.ndarray, np.ndarray]:
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32
    )
    return points, np.array([[0, 1, 2]], np.int32)


def _visual(present: bool = True) -> tuple[Any, _Renderer, np.ndarray]:
    from pxr import Usd

    from sensetwin.content.audio_particle_visual import ParticleMeshVisual

    points, triangles = _geometry()
    renderer = _Renderer(Usd.Stage.CreateInMemory(), present)
    return ParticleMeshVisual(renderer, points, triangles), renderer, points


def test_the_mesh_is_authored_into_the_live_stage() -> None:
    visual, renderer, points = _visual()
    prim = renderer.stage.GetPrimAtPath(PATH)

    assert prim.IsValid()
    assert len(prim.GetAttribute("points").Get()) == len(points)

    visual.close()


def test_one_binding_serves_every_frame_of_an_export() -> None:
    visual, renderer, points = _visual()

    visual.update(points)
    visual.update(points + np.float32(1.0))

    assert renderer.native.bound == [(PATH, "points")]
    assert renderer.native.bindings[0].writes[-1].tolist() == (
        points + np.float32(1.0)
    ).tolist()


def test_the_stage_keeps_the_current_deformation() -> None:
    visual, renderer, points = _visual()
    moved = points + np.float32(2.0)

    visual.update(moved)

    prim = renderer.stage.GetPrimAtPath(PATH)
    stored = np.array(prim.GetAttribute("points").Get())
    assert np.allclose(stored, moved)


def test_a_new_export_drops_the_old_binding_and_rebinds() -> None:
    visual, renderer, points = _visual()
    visual.update(points)
    stale = renderer.native.bindings[0]

    renderer.export_epoch = 1
    visual.update(points)

    assert len(renderer.native.bound) == 2
    assert stale.unbound is False
    assert visual.bound_epoch == 1


def test_close_unbinds_the_binding_it_still_owns() -> None:
    visual, renderer, points = _visual()
    visual.update(points)

    visual.close()

    assert renderer.native.bindings[0].unbound is True
    assert visual.binding is None


def test_close_after_a_rebuild_leaves_the_dead_handle_alone() -> None:
    visual, renderer, points = _visual()
    visual.update(points)
    stale = renderer.native.bindings[0]

    renderer.export_epoch = 1
    visual.close()

    assert stale.unbound is False
    assert visual.binding is None


def test_a_mesh_outside_the_loaded_scene_names_the_problem() -> None:
    visual, _, _ = _visual(present=False)

    with pytest.raises(
        RuntimeError, match="not in the renderer's loaded scene"
    ):
        visual.bind()

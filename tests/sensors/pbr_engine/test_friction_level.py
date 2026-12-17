"""Analytic world-force projection regressions for bilateral modal friction."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_render import (
    SPEC, CompiledGroup, CompiledGroupPlan, Group, GroupDiagnostics,
    GroupObject, _compiled, _observation, _plan, _prepare, _renderer,
    _source, merge, namespaced,
)
from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_bank import _group_map
from sensetwin.sensors.audio.pbr_engine.physics.graph.traction import (
    channel_frame,
)


FRAME_A = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
FRAME_B = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
MAP_A = np.array([[1., 2., 3.]])
MAP_B = np.array([[-2., 1., .5]])


def _world_source(scale=1.0):
    force = np.tile(scale * np.array([0., 2., 3.]), (2, 1))
    return replace(
        _source(power=1.e6), normal=np.tile([1., 0., 0.], (2, 1)),
        tangential_force_world_n=force)


def _framed_plan(*, same_group):
    if same_group:
        spec = merge((
            namespaced("A", SPEC), namespaced("B", SPEC)))
        compiled = replace(
            _compiled("A", MAP_A, spec=spec, count=2),
            port_vectors={"A.plate.p0": MAP_A, "B.plate.p0": MAP_B},
            port_vector_frames={"A.plate.p0": FRAME_A,
                                "B.plate.p0": FRAME_B})
        group = Group("AB", (GroupObject("A", SPEC, 1.),
                             GroupObject("B", SPEC, 1.)))
        item = CompiledGroup(group, compiled, np.zeros((0, 1)))
        return CompiledGroupPlan(
            (item,), (), (), GroupDiagnostics(1, 0, 0, (), ()))
    first = replace(
        _compiled("A", MAP_A),
        port_vector_frames={"A.plate.p0": FRAME_A})
    second = replace(
        _compiled("B", MAP_B),
        port_vector_frames={"B.plate.p0": FRAME_B})
    return _plan((("A", first), ("B", second)))


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("same_group", [True, False])
def test_world_force_projection_ignores_local_port_frames(
        native_lib, same_group, scale):
    """Changing local frames cannot rotate a force already in group axes."""
    prepared = _prepare(
        _renderer(native_lib), _observation((_world_source(scale),)),
        _framed_plan(same_group=same_group))
    force = np.array([0., 2., 3.]) * scale
    expected = float(((MAP_B - MAP_A) @ force)[0])
    if same_group:
        np.testing.assert_allclose(
            prepared.sources[0].banks[0].drive[0, :96], expected)
    else:
        first, second = prepared.sources[0].banks
        np.testing.assert_allclose(
            first.drive[0, :96], -float((MAP_A @ force)[0]))
        np.testing.assert_allclose(
            second.drive[0, :96], float((MAP_B @ force)[0]))


def test_force_scaling_gives_linear_pressure_and_quadratic_energy(native_lib):
    """No hidden normalization may replace the physical F -> p linearity."""
    renderer = _renderer(native_lib)
    plan = _framed_plan(same_group=False)
    first = _prepare(
        renderer, _observation((_world_source(1.0),)), plan)
    second = _prepare(
        renderer, _observation((_world_source(2.0),)), plan)
    audio_one, meta_one = render_prepared_raw(renderer, first, False)
    audio_two, meta_two = render_prepared_raw(renderer, second, False)
    np.testing.assert_allclose(
        audio_two, 2.0 * audio_one, rtol=1.e-12, atol=1.e-14)
    for name in ("friction_input_work_j", "friction_radiated_energy_j"):
        assert meta_two[name] == pytest.approx(4.0 * meta_one[name])


def test_posed_modal_rows_rotate_body_force_into_group_axes():
    """A 90-degree member pose rotates B, not the already-group force."""
    body = channel_frame((0., 0., 1.), (1., 0., 0.))
    group = channel_frame((0., 0., 1.), (0., 1., 0.))
    port = SimpleNamespace(
        id="p0", normal=(0., 0., 1.), direction=(1., 0., 0.),
        group_normal=(0., 0., 1.), group_direction=(0., 1., 0.))
    compiled = SimpleNamespace(
        spec=SimpleNamespace(elements=(SimpleNamespace(
            id="plate", ports=(port,)),)),
        port_vectors={"plate.p0": MAP_A},
        port_vector_frames={"plate.p0": body})
    rotation = group @ body.T
    np.testing.assert_allclose(rotation, [[0., -1., 0.],
                                          [1., 0., 0.],
                                          [0., 0., 1.]])
    np.testing.assert_allclose(_group_map(compiled, "plate.p0"),
                               MAP_A @ rotation)

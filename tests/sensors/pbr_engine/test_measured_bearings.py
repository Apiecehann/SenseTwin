"""Exercise moving local bearings on the measured point clock."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_binding import _freeze
from sensetwin.sensors.audio.automatic_contact_point_scene import (
    render_measured_interval as render,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_measured_point_scene import _pose, _record
from test_native_parity import native_lib
from test_point_bearings import _obs, _rail, _rim
from test_point_scene import observations
from test_point_trial import DT


def _moving(obs):
    binding, = obs.point_bindings
    poses = binding.context.event_body_poses
    frames = [[_pose(p, i) for p in poses] for i in (1, 2, 3)]
    rows = [[(*p.position_world_m, *p.quaternion_world_xyzw) for p in frame]
            for frame in frames[:-1]]
    columns = (_freeze("body_pose_pre", np.array(rows, np.float32)),
               _freeze("pose_body", np.array([10, 11], np.int32)))
    context = replace(binding.context, event_body_poses=tuple(frames[-1]))
    return replace(obs, point_bindings=(replace(
        binding, context=context, columns=binding.columns + columns),))


def _world(points, index):
    angle = .028 * index
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return points @ rotation + [.0005 * index, 0., .02]


def _arms(step):
    groups = step.normals.scenes[0].plan.groups
    block = next(m for g in groups for m in g.group.members if m.id == "B")
    ports = {p.id: p.position for p in block.spec.elements[0].ports}
    return [ports[b.split(".")[-1]] for _, b in step.normals.refs.values()]


@pytest.mark.parametrize("mesh,count", [(_rim(), 8), (_rail(True), 2)])
@pytest.mark.parametrize("partial", [True, False])
def test_moving_support(native_lib, observations, mesh, count, partial):
    points = np.asarray(mesh.vertices_m)[:count].copy()
    points[:, 0] *= .95
    loads = np.arange(1., len(points) + 1.)
    if partial:
        loads[1:] = 0.
    obs = _obs(observations, _world(points, 1), [1] * len(points), loads)
    active, quiet = render(NativeBatch(native_lib), _moving(obs),
                           bearing_meshes={1: mesh})
    np.testing.assert_allclose(_arms(active), points[loads > 0], atol=1e-9)
    increments = active.normals.capture.steps[0].increments
    np.testing.assert_allclose([i.impulse_ns for i in increments],
                               DT * loads)
    assert all(r <= tol for r, tol in active.residuals().values())
    assert not quiet.verified.drives


def test_repeated_world_point(native_lib, observations):
    points = [(0., 0., .01)] * 2
    obs = _moving(_obs(observations, points, [1, 1], [1., 2.]))
    binding, = obs.point_bindings
    a, b = binding.clock
    clock = (replace(a, points=a.points[:1]), replace(b, points=a.points[1:]))
    counts = _freeze("point_count", np.ones(2, np.int32))
    columns = tuple(counts if c.name == counts.name else c
                    for c in binding.columns)
    binding = replace(binding, columns=columns, clock=clock)
    obs = replace(obs, point_bindings=(binding,))
    first, second = render(NativeBatch(native_lib), obs,
                           bearing_meshes={1: _rail(True)})
    i = np.arange(1, 3)
    expected = np.c_[-.0005 * i * np.cos(.028 * i),
                     .0005 * i * np.sin(.028 * i), np.full(2, -.01)]
    np.testing.assert_allclose(_arms(first), expected, atol=1e-9)
    assert second.verified.drives


@pytest.mark.parametrize("kind", ["point", "area"])
def test_other_face_stays_authored(native_lib, observations, kind):
    obs = _moving(_obs(observations, [(0., 0., .01)], [1], [1.]))
    a, b = obs.group_objects
    plate, = a.spec.elements
    p, mount = plate.ports
    plate = replace(plate, ports=(replace(p, kind=kind), mount))
    a = replace(a, spec=replace(a.spec, elements=(plate,)))
    obs = replace(obs, group_objects=(a, b))
    active, _ = render(NativeBatch(native_lib), obs,
                       bearing_meshes={1: _rail(True)})
    assert active.normals.refs[0] == ("A.face.p", "B.face.bearing_1_0")
    assert active.verified.drives


def test_friction_parity(native_lib, observations):
    obs = _record(observations[0])
    batch = NativeBatch(native_lib)
    baseline = render(batch, obs, observation_start_s=0.)
    result = render(batch, obs, observation_start_s=0.,
                    bearing_meshes={1: _rim()})
    for a, b in zip(baseline, result, strict=True):
        assert a.normals.refs == b.normals.refs
        assert a.residuals() == b.residuals()
        assert a.normals.scenes[0].motion == b.normals.scenes[0].motion
        np.testing.assert_array_equal(a.verified.pressure[0, "near"],
                                      b.verified.pressure[0, "near"])

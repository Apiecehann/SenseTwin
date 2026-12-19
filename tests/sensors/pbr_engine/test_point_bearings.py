"""Exercise stationary mesh bearings through the native point stream."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_bearings import BearingMesh
from sensetwin.sensors.audio.automatic_contact_io import AutomaticContactBatch
from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_increment,
)
from sensetwin.sensors.audio.automatic_contact_point_context import BodyPose
from sensetwin.sensors.audio.automatic_contact_point_scene import (
    observed_scenes, render_observed_interval,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_native_parity import native_lib
from test_point_scene import observations
from test_point_trial import DT, POINT_VECTORS, _data


def _rim():
    theta = np.arange(8) * np.pi / 4
    ring = .008 * np.c_[np.cos(theta), np.sin(theta)]
    base = np.c_[ring, np.full(8, -.01)]
    vertices = np.vstack((base, (0., 0., .01)))
    faces = [(i, (i + 1) % 8, 8) for i in range(8)]
    return BearingMesh("face", vertices, faces)


def _context(obs, tilt):
    c = obs.point_bindings[0].context
    registry = replace(c.registry, shape_members={0: "A", 1: "B", 2: "B"})
    q = (0., np.sin(tilt / 2), 0., np.cos(tilt / 2))
    z = .01 + .01 * np.cos(tilt) + .008 * np.sin(tilt)
    poses = (BodyPose(0, 10, (0.,) * 3, (0., 0., 0., 1.)),
             BodyPose(0, 11, (0., 0., z), q))
    policy = replace(c.policy, capture_radius_m=.009,
                     graph_normal_drift_deg=10.)
    return replace(c, registry=registry, policy=policy,
                   shape_body={0: 10, 1: 11, 2: 11},
                   shape_world=dict.fromkeys(range(3), 0),
                   contact_body_poses=poses, event_body_poses=poses)


def _binding(context, points, shapes, loads):
    data = _data()
    count = len(points)
    for name in (*POINT_VECTORS, "world", "shape0"):
        data[name] = np.repeat(data[name][:1], count, axis=0)
    data["point_count"][0] = count
    data["point_world_m"][:] = points
    data["shape1"] = np.array(shapes, np.int32)
    data["body0"] = np.full(count, 10, np.int32)
    data["body1"] = np.full(count, 11, np.int32)
    data["force_on_body0_world_n"][:] = 0.
    data["force_on_body0_world_n"][:, 2] = -np.asarray(loads)
    batch = AutomaticContactBatch(
        5, 24, 1. + 2 * DT, 2 * DT, (), (), (), {}, {},
        context.shape_body, context.shape_world, context.body_world,
        contact_points=data)
    binding = bind_increment(batch, (), sample_index=5, start_s=1.,
                             substeps=2, funding_interval=(1., 1. + 2 * DT))
    return replace(binding, context=context)


def _obs(observations, points, shapes, loads, tilt=0.):
    obs = observations[0]
    a, b = obs.group_objects
    b = replace(b, spec=replace(b.spec, support_ports=()))
    context = _context(obs, tilt)
    binding = _binding(context, points, shapes, loads)
    return replace(obs, group_objects=(a, b), point_bindings=(binding,))


def test_closed_rim(native_lib, observations):
    mesh = _rim()
    points = mesh.vertices_m[:8] + [0., 0., .02]
    obs = _obs(observations, points, [1] * 8, np.arange(1., 9.))
    first, quiet = render_observed_interval(
        NativeBatch(native_lib), obs, bearing_meshes={1: mesh})
    assert len(set(first.normals.refs.values())) == 8
    increments = first.normals.capture.steps[0].increments
    np.testing.assert_allclose([i.impulse_ns for i in increments],
                               DT * np.arange(1., 9.))
    assert all(r <= tol for r, tol in first.residuals().values())
    _check_arms(first.normals, points)
    assert not quiet.verified.drives
    assert np.any(quiet.verified.pressure[0, "near"])


def _check_arms(mapped, points):
    groups = mapped.scenes[0].plan.groups
    members = {m.id: m for g in groups for m in g.group.members}
    block = members["B"]
    ports = {p.id: p.position for p in block.spec.elements[0].ports}
    arms = [ports[pair[1].split(".")[-1]] for pair in mapped.refs.values()]
    np.testing.assert_allclose(arms, points - block.pose.position)


def test_tilted_rim_and_detachment(native_lib, observations):
    angle = .1
    x = .008 * np.cos(angle) - .01 * np.sin(angle)
    points = [(x, 0., .01), (-.008, 0., .012)]
    obs = _obs(observations, points, [1, 1], [1., 0.], angle)
    first, _ = render_observed_interval(
        NativeBatch(native_lib), obs, bearing_meshes={1: _rim()})
    assert set(first.normals.refs) == {0}
    detached = _obs(observations, points, [1, 1], [0., 0.], angle)
    quiet, _ = render_observed_interval(
        NativeBatch(native_lib), detached, bearing_meshes={1: _rim()})
    assert not quiet.normals.refs
    assert not quiet.verified.drives


def _rail(subdivide):
    vertices = ((-.009, 0., -.01), (.009, 0., -.01),
                (0., 0., .01), (0., 0., -.01))
    faces = ((0, 3, 2), (3, 1, 2)) if subdivide else ((0, 1, 2),)
    return BearingMesh("face", vertices, faces)


def test_coincident_shapes_and_subdivision(native_lib, observations):
    obs = _obs(observations, [(0., 0., .01)] * 3, [1, 2, 1], [1., 2., 3.])
    batch = NativeBatch(native_lib)
    a, b = (render_observed_interval(
        batch, obs, bearing_meshes={1: _rail(flag), 2: _rail(flag)})[0]
            for flag in (False, True))
    refs = a.normals.refs
    assert refs[0] == refs[2] != refs[1]
    assert len(a.normals.capture.steps[0].increments) == 3
    assert len(next(iter(a.verified.drives.values()))) == 2
    np.testing.assert_array_equal(a.verified.pressure[0, "near"],
                                  b.verified.pressure[0, "near"])
    with pytest.raises(ValueError, match="missing bilateral"):
        render_observed_interval(batch, obs, bearing_meshes={1: _rail(True)})


def test_missing_geometry(observations):
    obs = _obs(observations, [(0., 0., .01)], [1], [1.])
    mesh = _rim()
    shifted = replace(mesh, vertices_m=mesh.vertices_m + (1., 0., 0.))
    with pytest.raises(ValueError, match="unique mesh support"):
        observed_scenes(obs, bearing_meshes={1: shifted})
    with pytest.raises(ValueError, match="unknown bearing shape"):
        observed_scenes(obs, bearing_meshes={3: mesh})


def test_friction_retains_ownership(native_lib, observations):
    obs = observations[0]
    batch = NativeBatch(native_lib)
    expected = render_observed_interval(batch, obs)
    actual = render_observed_interval(batch, obs, bearing_meshes={1: _rim()})
    for a, b in zip(expected, actual, strict=True):
        assert a.normals.refs == b.normals.refs
        np.testing.assert_array_equal(a.verified.pressure[0, "near"],
                                      b.verified.pressure[0, "near"])

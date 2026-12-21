"""Completed interval reconstruction on the native automatic path."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_binding import (
    bind_window,
)
from sensetwin.sensors.audio.automatic_contact_point_stream import (
    render_point_interval,
)
from sensetwin.sensors.audio.automatic_contact_solve import seal
from sensetwin.sensors.audio.pbr_engine.render import point_reconstruction
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind, make_job,
)
from sensetwin.sensors.audio.pbr_engine.render.point_reconstruction import (
    _batch_paths, _motion, _pair, _paths, reconstruction,
)
from sensetwin.sensors.audio.pbr_engine.render.surface_field import (
    ContactPath, SurfacePath, profiles,
)
from test_native_parity import native_lib
from test_point_recovery import _batch, _render, _saved
from test_point_stream import _compare, _observation
from test_point_trial import _data, _row, scene


def _face(shape, x=0., speed=.5):
    mat = resolve_si_material("steel")
    v = (speed, 0., 0.)
    return SurfacePath(shape, mat, (x, .02, .03), v, v)


def _slide(speed=.5):
    return ContactPath(192, 0, 3., .01, _face(42, speed=speed),
                       _face(9, speed=-speed))


def test_retrace_and_shape_identity(native_lib):
    batch = NativeBatch(native_lib)
    forward = _slide()
    d = forward.samples * .5 / 48000
    reverse = replace(forward, a=_face(42, d, -.5), b=_face(9, -d, .5))
    other = replace(forward, a=_face(17))
    tracks = (forward, reverse, other, _slide(0.))
    a, b, c, rest = profiles(batch, tracks, 13)
    assert np.ptp(a) > .01
    np.testing.assert_allclose(a, b[::-1], atol=1.e-11, rtol=1.e-10)
    assert not np.array_equal(c, a)
    np.testing.assert_array_equal(rest, np.ones_like(a))
    np.testing.assert_array_equal(a, profiles(batch, (forward,), 13)[0])
    assert not np.array_equal(a, profiles(batch, (forward,), 18)[0])
    assert np.min(a) >= 0
    assert a.mean() == pytest.approx(1., abs=1.e-14)


def test_world_transform_and_reversal(native_lib, scene):
    batch = NativeBatch(native_lib)
    raw = _batch(0, 0, 96, "valid")
    mapped = _render(batch, scene, (raw,))[0].normals
    item, = mapped.capture.steps[0].increments
    data = raw.contact_points
    data["relative_velocity_m_s"][:] = (.5, 0., 0.)
    data["post_relative_velocity_m_s"][:] = (-.5, 0., 0.)
    pair = _pair(scene.plan, mapped.refs[0])
    entries = [(item, 96 / 48000, pair)]
    _, initial = next(_batch_paths(data, entries))
    _transform(data)
    _, moved = next(_batch_paths(data, entries))
    a, b = profiles(batch, (initial, moved), 11)
    assert np.ptp(a) > 0.
    np.testing.assert_allclose(a, b, atol=1.e-11)
    np.testing.assert_allclose(a, a[::-1], atol=1.e-11)


def _transform(data):
    data["relative_velocity_m_s"][:] = (0., .5, 0.)
    data["post_relative_velocity_m_s"][:] = (0., -.5, 0.)
    data["point_world_m"] += [7., -5., 2.]
    for side in ("pose0", "pose1"):
        data[side][:, :3] += [7., -5., 2.]
        data[side][:, 3:] = (0., 0., np.sqrt(.5), np.sqrt(.5))


def _strike(index, start, samples):
    raw = _batch(index, start, samples, "valid")
    data = raw.contact_points
    data["gap_valid"][:] = 1
    data["signed_gap_m"][:] = .00075
    data["relative_velocity_m_s"][:] = (0., 0., 3.)
    data["post_relative_velocity_m_s"][:] = (0., 0., -.2)
    seal(data)
    return raw


def _weights(batch, step, samples):
    mapped = step.normals
    apply = reconstruction(batch, ((mapped, 0),), 37)
    w = np.array([.5, .25, -2., .001, .002, .003])
    held = np.tile(w[:, None], samples)
    prediction = np.ones((6, samples))
    result = apply(mapped, 0, {0: held, -1: prediction.copy()})
    np.testing.assert_array_equal(prediction, result[-1])
    np.testing.assert_allclose(result[0].mean(axis=1), w, rtol=1.e-13)
    arm = np.array([4., -1., 2.])
    torque = np.cross(arm, result[0][:3].T).T + result[0][3:]
    np.testing.assert_allclose(torque.mean(axis=1), np.cross(arm, w[:3])
                               + w[3:], rtol=1.e-13)
    return result[0][2] / w[2]


def test_loaded_step_preserves_impulse_and_couple(native_lib, scene):
    batch = NativeBatch(native_lib)
    raw = _strike(0, 0, 480)
    active, = _render(batch, scene, (raw,))
    weights = _weights(batch, active, 480)
    # Positive gap divided by approach speed delays contact by 12 cells.
    assert np.all(weights[:12] == 0.)
    assert np.max(weights) > 1.
    assert np.min(weights) >= 0.
    assert weights[-1] == 0.
    held, = _render(batch, scene, (raw,), reconstruct=lambda n, i, w: w)
    assert active.verified.state != held.verified.state
    for key, sources in active.verified.drives.items():
        for event, drive in sources.items():
            ref = held.verified.drives[key][event].normal
            np.testing.assert_allclose(drive.normal, ref * weights)


def test_no_restrike_or_lookahead(native_lib, scene):
    batch = NativeBatch(native_lib)
    rows = (_strike(0, 0, 64), _batch(1, 64, 24, "fault"),
            _strike(2, 88, 64))
    start, gap, end = _render(batch, scene, rows)
    assert reconstruction(batch, ((end.normals, 0),), 37) is None
    a, b, c = _saved(rows)
    first, = _render(batch, scene, (a,))
    _compare(start.verified, first.verified)
    after, resumed = _render(batch, scene, (b, c), first)
    _compare(gap.verified, after.verified)
    _compare(end.verified, resumed.verified)


def test_corrupt_partition_never_publishes(native_lib):
    batch = NativeBatch(native_lib)
    weights = np.full(16, 21.)
    job = make_job(PbrJobKind.RECONSTRUCTION,
                   rows=np.ones((2, 26)), seeds=np.ones((2, 2), np.int32),
                   offsets=np.array([0, -1, 16], np.int32),
                   n_rows=2, n_samples=16, weights=weights)
    with pytest.raises(ValueError, match="rejected"):
        batch.run([job])
    np.testing.assert_array_equal(weights, 21.)


def _slide_observation(scene):
    obs = _observation(scene, _data())
    prior, = obs.point_bindings
    raw = _batch(0, 0, 96, "valid")
    data = raw.contact_points
    data["torque_on_body0_contact_nm"][:] = (.001, -.002, .003)
    seal(data)
    row = replace(_row(), sample_time_s=0., start_s=0., end_s=96 / 48000,
                  shape_pairs=((0, 1),))
    binding, = bind_window((raw,), (row,), {"point_stream": 3})
    obs.point_bindings = (replace(binding, context=prior.context),)
    return obs


def test_bilateral_slide_and_missing_material(native_lib, scene, monkeypatch):
    batch = NativeBatch(native_lib)
    args = batch, _slide_observation(scene), {0: scene}
    active, = render_point_interval(*args)
    held, = render_point_interval(*args, reconstruct=lambda n, i, w: w)
    for key, sources in active.verified.drives.items():
        for event, drive in sources.items():
            ref = held.verified.drives[key][event]
            assert np.ptp(drive.friction, axis=1).max() > 0.
            np.testing.assert_allclose(np.mean(drive, axis=-1),
                                       np.mean(ref, axis=-1), atol=1.e-13)
    monkeypatch.setattr(point_reconstruction, "resolve_si_material",
                        {}.__getitem__)
    unknown, = render_point_interval(*args)
    _compare(unknown.verified, held.verified)


def _scalar_path(data, item, dt, pair):
    """Reference the original per-point projection and frame rotation."""
    from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
        _rotate,
    )

    i = item.point.ordinal
    normal = np.array(data["normal_a_to_b"][i], dtype=float)
    normal /= np.linalg.norm(normal)
    velocity = np.array([data["relative_velocity_m_s"][i],
                         data["post_relative_velocity_m_s"][i]], float)
    axial = velocity @ normal
    tangent = velocity - axial[:, None] * normal
    samples = round(dt * 48000)
    pulse = point_reconstruction._pulse(item, data, samples, axial, *pair)
    if not pulse[1] and not np.any(tangent):
        return None
    q = np.array([data["pose0"][i, 3:], data["pose1"][i, 3:]], float)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    local = _rotate(np.stack((-tangent, tangent)), q[:, None], inverse=True)
    faces, radius = pair
    a, b = (SurfacePath(item.point.shapes[k], face.material,
                        data[f"point{k}_local_m"][i], *local[k])
            for k, face in enumerate(faces))
    return ContactPath(samples, item.point.world, item.impulse_ns / dt,
                       radius, a, b, *pulse)


def _mixed_entries(data, item, pair):
    rng = np.random.default_rng(125)
    for name in ("normal_a_to_b", "relative_velocity_m_s",
                 "post_relative_velocity_m_s", "pose0", "pose1",
                 "point0_local_m", "point1_local_m"):
        data[name][:] = rng.normal(size=data[name].shape)
    data["normal_a_to_b"][:6] = (0., 0., 1.)
    data["relative_velocity_m_s"][:6] = (0., 0., 1.)
    data["post_relative_velocity_m_s"][:6] = (0., 0., 0.)
    data["gap_valid"][:2] = 1
    data["signed_gap_m"][:2] = 1.
    for i in rng.permutation(len(data["pose0"])):
        point = replace(item.point, ordinal=int(i))
        varied = replace(item, point=point, onset_s=-float(i % 2),
                         unloaded_before=not i % 2)
        yield varied, (8 + i % 6) / 48000, pair


def _scalar_paths(data, entries):
    for entry in entries:
        path = _scalar_path(data, *entry)
        if path is not None:
            yield entry[0].identity, path


def test_legacy_holds_still_require_original_rows(scene):
    binding, = _observation(scene, _data()).point_bindings
    mapped = SimpleNamespace(binding=binding)
    assert reconstruction(None, ((mapped, 0),), 0) is None
    mapped.binding = replace(binding, original_rows=())
    with pytest.raises(ValueError, match="missing or foreign original rows"):
        reconstruction(None, ((mapped, 0),), 0)


def test_single_solver_point_preserves_both_surface_frames():
    data = _batch(0, 0, 8, "valid", rows=2).contact_points
    point = SimpleNamespace(ordinal=1, shapes=(8, 9))
    data["normal_a_to_b"][1] = (0, 0, 2)
    data["relative_velocity_m_s"][1] = (1, 2, 3)
    data["post_relative_velocity_m_s"][1] = (-4, 5, -6)
    data["pose0"][1, 3:] = (0, 0, 1, 1)
    data["pose1"][1, 3:] = (0, 0, 0, 1)
    data["point0_local_m"][1] = (1, 0, 0)
    data["point1_local_m"][1] = (0, 1, 0)
    faces = tuple(SimpleNamespace(material=m) for m in ("steel", "ceramic"))
    axial, tangent = _motion(data, point.ordinal)
    np.testing.assert_array_equal(axial, [3, -6])
    np.testing.assert_array_equal(tangent, [[1, 2, 0], [-4, 5, 0]])
    a, b = _paths(data, point, tangent, faces)
    assert (a.shape, a.material) == (8, "steel")
    assert (b.shape, b.material) == (9, "ceramic")
    np.testing.assert_array_equal(a.anchor, [1, 0, 0])
    np.testing.assert_array_equal(b.anchor, [0, 1, 0])
    np.testing.assert_allclose([a.before, a.after], [[-2, 1, 0], [-5, -4, 0]])
    np.testing.assert_array_equal([b.before, b.after], tangent)


def test_batched_frames_match_scalar_paths(native_lib, scene):
    batch = NativeBatch(native_lib)
    raw = _batch(0, 0, 8, "valid")
    mapped = _render(batch, scene, (raw,))[0].normals
    item, = mapped.capture.steps[0].increments
    pair = _pair(scene.plan, mapped.refs[0])
    data = _batch(0, 0, 8, "valid", rows=257).contact_points
    entries = list(_mixed_entries(data, item, pair))
    actual = dict(_batch_paths(data, entries))
    expected = dict(_scalar_paths(data, entries))
    assert len(expected) == 253
    assert list(expected) == list(actual)
    for key, path in expected.items():
        np.testing.assert_array_equal(path.row(), actual[key].row())
    want = profiles(batch, tuple(expected.values()), 41)
    got = profiles(batch, tuple(actual.values()), 41)
    np.testing.assert_array_equal(np.concatenate(want), np.concatenate(got))

"""Completed interval reconstruction on the native automatic path."""

from dataclasses import replace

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
    _pair, _path, reconstruction,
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
    initial = _path(item, data, 96 / 48000, pair)
    _transform(data)
    moved = _path(item, data, 96 / 48000, pair)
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

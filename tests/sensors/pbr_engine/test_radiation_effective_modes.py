"""Effective-mode assembly parity and exact fixed-receiver reuse."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    assembly_radiation_source as assembly, posed_radiation, radiation_batch,
    radiation_track, radiation_track_blocks,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.drive_calibration import (
    GroupedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates, _SilentAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.physics.radiation_track import (
    project_aperture, project_aperture_track,
)
from test_moving_geometry_warp import numpy_moving_geometry

_FREQUENCIES = np.array([210.0, 470.0, 830.0])
_RECEIVER = np.array([0.31, -0.17, 0.94])


@pytest.fixture(autouse=True)
def explicit_numpy_geometry(monkeypatch):
    original = radiation_batch.execute_window
    with numpy_moving_geometry(), monkeypatch.context() as patch:
        patch.setattr(
            radiation_batch, "execute_window",
            lambda tasks, **kwargs: original(
                tasks, **{**kwargs, "backend": "numpy"}))
        yield


def _aperture():
    points = np.array([[0., 0., 0.], [.1, 0., 0.],
                       [0., .08, 0.], [.04, .03, .01]])
    return SurfaceAperture(
        points, np.array([.1, .2, .3, .4]),
        [(float(hz), .03) for hz in _FREQUENCIES],
        lambda index, values: np.cos((index + 1) * values[:, 0]),
        sides=((0., 1.), (-.006, -.8)),
    )


def _block():
    return np.array([[1. + 2.j, -.3, .5 + .2j],
                     [.2 - .1j, 1.5j, -.7],
                     [0., -.2 + .3j, 1. - .5j]])


def _fixed(receiver):
    return lambda times: np.broadcast_to(receiver, np.shape(times) + (3,))


def _source(aperture=None, block=None):
    aperture = _aperture() if aperture is None else aperture
    block = _block() if block is None else block
    return assembly.AssemblyRadiationSource(
        (aperture,), {}, (block,), _FREQUENCIES,
        (np.zeros(len(block)),), (None,), block.shape[1],
        scale=[2., .5, 1.5],
    )


def _full_track(aperture, receivers, receiver_at, sample_rate):
    return project_aperture_track(
        aperture, _FREQUENCIES, receivers, receiver_at, sample_rate)


def test_dense_complex_block_matches_full_static_and_track_parity():
    source = _source()
    aperture, block = source.apertures[0], source.blocks[0]
    receivers = np.tile(_RECEIVER, (5, 1))
    for actual, full in (
            (source.gain(_RECEIVER), project_aperture(
                aperture, _FREQUENCIES, _RECEIVER)),
            (source.gain_track(receivers, _fixed(_RECEIVER), 1000.),
             _full_track(aperture, receivers, _fixed(_RECEIVER), 1000.))):
        expected = (np.einsum("fc,cf->f", full, block) if full.ndim == 2
                    else np.einsum("fsc,cf->fs", full, block))
        expected = (expected * source.scale if expected.ndim == 1
                    else expected * source.scale[:, None])
        np.testing.assert_allclose(actual, expected, rtol=2.e-13, atol=2.e-14)


def test_effective_mode_frequency_blocking_matches_full(monkeypatch):
    aperture, block = _aperture(), _block()
    receivers = np.tile(_RECEIVER, (5, 1))
    expected = np.einsum(
        "fsc,cf->fs", _full_track(
            aperture, receivers, _fixed(_RECEIVER), 1000.), block)
    monkeypatch.setattr(radiation_track_blocks, "_MAX_KERNEL_ELEMENTS", 8)
    monkeypatch.setattr(radiation_track_blocks, "_MAX_NODE_BLOCK", 2)
    actual = project_aperture_track(
        aperture, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.,
        effective_modes=block.T)
    np.testing.assert_allclose(actual, expected, rtol=2.e-13, atol=2.e-14)


def test_coordinate_count_is_independent_of_frequency_count():
    aperture = _aperture()
    aperture = SurfaceAperture(
        aperture.points, aperture.weights, aperture.rows[:2],
        aperture.shape, sides=aperture.sides)
    block = np.array([[1. + 2.j, -.3, .5 + .2j],
                      [.2 - .1j, 1.5j, -.7]])
    source = _source(aperture, block)
    receivers = np.tile(_RECEIVER, (5, 1))
    receivers[:, 0] += .001 * np.arange(5)
    times = np.arange(5) / 1000.

    def moving(values):
        x = np.interp(values, times, receivers[:, 0])
        return np.stack((x, np.full_like(x, _RECEIVER[1]),
                         np.full_like(x, _RECEIVER[2])), axis=-1)

    full = _full_track(aperture, receivers, moving, 1000.)
    expected = np.einsum("fsc,cf->fs", full, block) * source.scale[:, None]
    np.testing.assert_allclose(
        source.gain_track(receivers, moving, 1000.),
        expected, rtol=2.e-13, atol=2.e-14)


def test_opposite_complex_components_cancel_coherently():
    source = _source()
    other = _source()
    combined = assembly.AssemblyRadiationSource(
        source.apertures + other.apertures, {},
        (source.blocks[0], -source.blocks[0]), source.frequencies,
        source.fallback_amplitudes + other.fallback_amplitudes,
        source.anchors + other.anchors, source.mode_count)
    receivers = np.tile(_RECEIVER, (3, 1))
    np.testing.assert_array_equal(combined.gain(_RECEIVER), 0.)
    np.testing.assert_array_equal(
        combined.gain_track(receivers, _fixed(_RECEIVER), 1000.), 0.)


@pytest.mark.parametrize("wrapper", ["boundary", "coordinates", "grouped",
                                    "frame", "silent"])
def test_effective_modes_recurse_through_coordinate_wrappers(wrapper):
    aperture = _aperture()
    if wrapper in ("grouped", "frame"):
        aperture = SurfaceAperture(
            aperture.points, aperture.weights, aperture.rows[:2],
            aperture.shape, sides=aperture.sides)
    if wrapper == "boundary":
        wrapped = BoundaryAperture(aperture, aperture)
        block = np.eye(6)[:, :3]
    elif wrapper == "coordinates":
        wrapped = _Coordinates([aperture], aperture)
        block = np.eye(6)[:, :3]
    elif wrapper == "grouped":
        wrapped = GroupedAperture([([1, 0], aperture)], 2)
        block = np.array([[1., 0., .2], [0., 1., -.3]])
    elif wrapper == "frame":
        wrapped = object.__new__(FrameAperture)
        wrapped.surface = aperture
        wrapped.inverse = np.array([[1., .2], [.3, .8]])
        block = np.array([[1., 0., .2], [0., 1., -.3]])
    else:
        wrapped, block = _SilentAperture(), np.ones((1, 3))
    receivers = np.tile(_RECEIVER, (3, 1))
    full = _full_track(wrapped, receivers, _fixed(_RECEIVER), 1000.)
    actual = project_aperture_track(
        wrapped, _FREQUENCIES, receivers, _fixed(_RECEIVER), 1000.,
        effective_modes=block.T)
    np.testing.assert_allclose(
        actual, np.einsum("fsc,cf->fs", full, block),
        rtol=2.e-13, atol=2.e-14)


def _pose(position=(0., 0., 0.), quaternion=(0., 0., 0., 1.)):
    return np.r_[position, quaternion]


def test_posed_constant_matches_fixed_receiver_with_explicit_numpy(monkeypatch):
    base = _source()
    poses = np.tile(_pose((.1, -.2, .3)), (6, 1))
    posed = PosedRadiationSource(base, poses)
    receivers = np.tile(_RECEIVER, (6, 1))
    metrics = []
    original = radiation_batch.execute_window

    def measured(tasks, **kwargs):
        values, result = original(tasks, return_metrics=True, **kwargs)
        metrics.append(result)
        return values

    monkeypatch.setattr(radiation_batch, "execute_window", measured)
    first = posed.gain_track(receivers, _fixed(_RECEIVER), 1000.)
    second = posed.gain_track(receivers, _fixed(_RECEIVER), 1000.)
    local = _RECEIVER - poses[0, :3]
    expected = np.broadcast_to(base.gain(local)[:, None], first.shape)
    np.testing.assert_allclose(first, expected, rtol=2.e-13, atol=2.e-14)
    np.testing.assert_array_equal(first, second)
    assert len(metrics) == 2
    assert all(item["backend"] == "numpy" for item in metrics)
    assert all(item["launch_count"] == item["h2d_count"] == 0
               for item in metrics)
    assert all(len(item["tasks"]) == 1 for item in metrics)


def test_posed_moving_receiver_never_uses_constant_gain_cache(monkeypatch):
    base = _source()
    posed = PosedRadiationSource(base, np.tile(_pose(), (5, 1)))
    receivers = np.tile(_RECEIVER, (5, 1))
    receivers[:, 0] += .01 * np.arange(5)

    def forbidden(*args, **kwargs):
        raise AssertionError("moving receiver used constant gain cache")

    monkeypatch.setattr(PosedRadiationSource, "_constant_gain", forbidden)
    actual = posed.gain_track(receivers, _fixed(receivers[0]), 1000.)
    assert np.all(np.isfinite(actual))
    assert posed._constant_gains == {}


def test_posed_seam_and_moving_track_match_full_reference():
    base = _source()
    count = 14
    poses = np.tile(_pose(), (count, 1))
    poses[6:, 0] = .2
    receivers = np.tile(_RECEIVER, (count, 1))
    receivers[:, 0] += .002 * np.arange(count)
    times = np.arange(count) / 1000.

    def receiver_at(values):
        x = np.interp(values, times, receivers[:, 0])
        return np.stack((x, np.full_like(x, _RECEIVER[1]),
                         np.full_like(x, _RECEIVER[2])), axis=-1)

    geometry = _TrackGeometry(poses, times, receivers, 1000.)
    full = project_aperture_track(
        base.apertures[0], _FREQUENCIES, receivers, receiver_at, 1000.,
        track_geometry=geometry)
    expected = np.einsum("fsc,cf->fs", full, base.blocks[0])
    expected *= base.scale[:, None]
    actual = PosedRadiationSource(base, poses).gain_track(
        receivers, receiver_at, 1000.)
    np.testing.assert_allclose(actual, expected, rtol=2.e-13, atol=2.e-14)

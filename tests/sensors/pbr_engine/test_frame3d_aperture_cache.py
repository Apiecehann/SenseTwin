"""Rail shape rows are reusable without changing aperture projections."""
from __future__ import annotations

from copy import copy

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
    _surface_grid,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import frame3d_element


def _uncached(aperture, spec):
    owners, coordinates, normals = _surface_grid(spec)[2:]
    out = copy(aperture)
    out.surface = copy(aperture.surface)
    out.surface.shape = lambda index, _: aperture._shape(
        index, owners, coordinates, normals)
    return out


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("receiver", [(0.0, 0.0, 1.0), (4.0, 0.0, 0.0)])
@pytest.mark.parametrize("frequency", [1.0, 40.0, 500.0, 20_000.0])
def test_cached_rail_shapes_match_uncached_projection_bitwise(
        elastic, receiver, frequency):
    spec = frame3d_element("steel", (.30, .20, .15), (.02, .01),
                           elastic=elastic)
    aperture = FrameAperture(spec, 48 if elastic else 6,
                             np.eye(48 if elastic else 6), rigid=not elastic)
    uncached = _uncached(aperture, spec)
    assert not aperture._shape_rows.flags.writeable
    cached = aperture.with_receiver(receiver)
    scalar = uncached.with_receiver(receiver)
    assert cached._shape_rows is aperture._shape_rows
    expected = scalar.gain_at(frequency)
    actual = cached.gain_at(frequency)
    assert actual.tobytes() == expected.tobytes()


def test_cached_projection_does_not_rebuild_shape_rows():
    spec = frame3d_element("steel", (.30, .20, .15), (.02, .01),
                           elastic=True)
    aperture = FrameAperture(spec, 48, np.eye(48))
    expected = aperture.gain_at(500.0)

    def fail_if_rebuilt(*_args):
        raise AssertionError("cached rail shapes must be reused")

    aperture._shape = fail_if_rebuilt
    assert aperture.gain_at(500.0).tobytes() == expected.tobytes()
    redirected = aperture.with_receiver((4.0, 0.0, 0.0))
    assert np.all(np.isfinite(redirected.gain_at(500.0)))


def test_shape_rows_are_owned_by_each_aperture():
    thin = FrameAperture(frame3d_element(
        "steel", (.30, .20, .15), (.01, .005), elastic=True), 48, np.eye(48))
    expected = thin.gain_at(500.0)
    thick = FrameAperture(frame3d_element(
        "steel", (.30, .20, .15), (.02, .01), elastic=True), 48, np.eye(48))
    assert thin._shape_rows is not thick._shape_rows
    assert not np.shares_memory(thin._shape_rows, thick._shape_rows)
    assert thin.gain_at(500.0).tobytes() == expected.tobytes()

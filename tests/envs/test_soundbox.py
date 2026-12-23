"""Patch tests for trimmed Kirchhoff plates and their bonded saddle."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.aud05_graph import geometry
from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox_ritz import (
    Plates,
)


@pytest.fixture(scope="module")
def plate():
    return Plates(geometry(), 12)


def test_surface_and_mass(plate):
    box = plate.box
    x, y = box.outline.T
    area = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    delta = np.roll(box.outline, -1, axis=0) - box.outline
    rim = np.linalg.norm(delta, axis=1).sum()
    top = area - np.pi*box.radius**2
    mass, _, flow, both, volume = plate.matrices()
    assert both == pytest.approx(area+top, rel=1e-12)
    assert flow.sum() == pytest.approx(area-top, rel=1e-12)
    assert volume == pytest.approx((area-rim*box.wall)*box.depth)
    panels = top*box.top + area*box.back
    sides = rim*box.wall*box.depth
    bonded = sum(m.density*np.prod(m.size) for m in box.masses)
    expected = box.wood.density*(panels+sides) + bonded
    assert mass.sum() == pytest.approx(expected, rel=1e-12)


def test_quadratic_curvature_and_saddle(plate):
    g = plate.grid
    box = plate.box
    moments = g.moments(g.rim) - g.moments(g.hole)
    _, bend, v = plate.plate(moments, box.top)
    # Cardinal cubic coefficients reproducing x^2 + y^2 exactly.
    axis = (np.arange(g.n+3)-1-g.n/2)*g.h
    x = axis + g.origin[0]
    y = axis + g.origin[1]
    q = (x[:, None]**2 + y**2 - 2*g.h**2/3).ravel()
    nu = box.wood.poisson
    rigidity = box.wood.modulus * box.top**3 / (12*(1-nu**2))
    expected = 8*(1+nu)*rigidity*v.sum()
    assert q @ bend @ q == pytest.approx(expected, rel=1e-10)
    x, y, h = box.saddle
    np.testing.assert_allclose(
        plate.saddle() @ q, [-2*h*x, -2*h*y, x*x+y*y], atol=1e-14,
    )


def test_reject_aperture_crossing_edge(plate):
    box = replace(plate.box, radius=.12)
    with pytest.raises(ValueError, match="aperture"):
        Plates(box, 12)

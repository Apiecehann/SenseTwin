"""Moving overlap, memory and polynomial event completeness."""

import numpy as np
import pytest
from numpy.polynomial import Polynomial
from numpy.testing import assert_allclose

from sensetwin.sensors.audio.pbr_engine.physics.contact_field import (
    Accuracy, ContactField, Law, Panel, Path,
)


LAW = Law(1., 1., (.5, .25))
AREA = (0., 1., 0., 1.)


def path(gap, rate=0.):
    imposed = np.zeros((max(len(gap), 2), 3))
    imposed[:len(gap), 2] = gap
    imposed[1, 0] = rate
    return Path(
        [[0., 0., 0.]], np.zeros((3, 0)), np.empty((1, 0)),
        imposed, np.eye(3),
    )


def test_graze_between_impacts():
    gap = Polynomial.fromroots([.125, .25, .5, .5, .75, .875])
    pick = path(gap.coef)
    panel = Panel(0., 1., "a", AREA, lambda u, v: pick)
    result = ContactField(LAW).trial([panel]).result
    anti = gap.integ()
    impulse = anti(.125)-anti(.25)+anti(.75)-anti(.875)
    assert_allclose(result.linear_ns, [0., 0., impulse], atol=1.e-15)
    assert result.heat_j == 0.
    assert abs(result.residual_j) < 1.e-14
    assert_allclose(
        result.cells[0].touches_s, [.125, .25, .5, .75, .875],
    )


def test_overlap_release_and_reentry():
    def unload(u, v):
        if u < .5:
            return path([-1., 1.], .25)
        return path([-1.], .25)

    first = Panel(0, 1, "a", AREA, unload)
    half = (.5, 1., 0., 1.)
    slide = Panel(1, 2, "a", half, lambda u, v: path([-1.], .5))
    f = ContactField(LAW, Accuracy(seed=2))
    start = f.trial([first])
    start.commit()
    assert start.result.heat_j > 0.
    trial = f.trial([slide])
    trial.commit()
    assert trial.result.heat_j == pytest.approx(.0625)
    assert trial.result.opening_j == start.result.closing_j

    def reenter(u, v):
        if u < .5:
            return path([0., -1.])
        return path([-1.])

    final = f.trial([Panel(2, 3, "a", AREA, reenter)])
    assert final.result.closing_j == pytest.approx(.5625)
    assert abs(final.result.residual_j) < 1.e-14


def test_lost_loaded_patch_rejected():
    f = ContactField(LAW)
    held = path([-1.], .2)
    f.trial([Panel(0, 1, "a", AREA, lambda u, v: held)]).commit()
    for key, area in [("a", (0., .75, 0., 1.)), ("b", AREA)]:
        with pytest.raises(ArithmeticError, match="lost loaded"):
            f.trial([Panel(1, 2, key, area, lambda u, v: held)])


def test_spatial_refinement_and_temporal_nodes():
    panel = Panel(0, 1, "a", AREA, lambda u, v: path([-1.], .25*u**3))
    acc = Accuracy(absolute=.0001, max_step_s=.25)
    result = ContactField(LAW, acc).trial([panel]).result
    assert len(result.cells) > 16
    assert_allclose(result.modal_j, 0.)
    assert_allclose(result.imposed_j, -1/224, atol=.0001)
    assert len(result.cells[0].nodes) == 8
    with pytest.raises(ArithmeticError, match="quadrature"):
        ContactField(LAW, Accuracy(depth=1)).trial([panel])


def _reference(terms, steps):
    # Independent incremental return map, with no event locations.
    t = np.linspace(0., 1., steps+1)
    x, y, z = np.polynomial.polynomial.polyval(t, terms)
    pressure = np.maximum(0., -z)
    limits = np.outer(pressure, LAW.friction)
    steps_xy = np.diff(np.column_stack((x, y)), axis=0)
    shear = np.zeros_like(limits)
    heat = 0.
    for i, step in enumerate(steps_xy, 1):
        free = shear[i-1]-step
        shear[i] = np.clip(free, -limits[i], limits[i])
        heat += shear[i] @ (free-shear[i])
    traction = np.column_stack((shear, pressure))
    return np.append(np.trapezoid(traction, t, axis=0), heat)


def test_reversing_slider_against_refined_return_map():
    terms = np.array([
        [0., 0., .1], [4., 2., -2.], [-10., -2., 2.], [6., 0., 0.],
    ])
    pick = Path(
        [[0., 0., 0.]], np.zeros((3, 0)), np.empty((1, 0)),
        terms, np.eye(3),
    )
    panel = Panel(0., 1., "a", AREA, lambda u, v: pick)
    result = ContactField(LAW).trial([panel]).result
    exact = np.append(result.linear_ns, result.heat_j)
    coarse = _reference(terms, 4096)
    fine = _reference(terms, 32768)
    assert_allclose(fine, exact, atol=2.e-5)
    assert np.linalg.norm(fine-exact) < np.linalg.norm(coarse-exact)/5
    assert abs(result.residual_j) < 1.e-12

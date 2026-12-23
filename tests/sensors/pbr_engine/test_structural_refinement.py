"""Independent structural response, degeneracy and aperture checks."""

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph import PortSpec
from sensetwin.sensors.audio.pbr_engine.physics.modal import (
    convergence as cv,
    free_disk,
    free_panel,
    panel,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    PlateAperture,
    SurfaceAperture,
)


@pytest.mark.parametrize("material, dims", [
    ("wood_medium", (.28, .28, .02)),
    ("steel", (.38, .018, .012)),
])
def test_patch_converges_but_prescribed_unit_trace_still_fails(material, dims):
    mat = resolve_si_material(material)
    mass = mat.density_kg_m3 * np.prod(dims)
    geom = BodyGeometrySpec(mat.name, "flat_plate", mass, dims, dims[2],
                            "free")
    rows = panel.table(mat, geom)
    high = panel.table(mat, geom, 2 * len(rows))
    rate = 2 * np.pi * rows[0][2]

    def probe(entries):
        m, n, hz = np.asarray(entries).T
        q, w = np.polynomial.legendre.leggauss(24)
        phase = np.pi * q * dims[2] / 2
        x = np.cos(np.outer(m / dims[0], phase)) @ w / 2
        y = np.cos(np.outer(n / dims[1], phase)) @ w / 2
        return cv.response(hz, x * y, rate)

    assert np.max(cv.errors(probe(rows), probe(high))) <= .02
    with pytest.raises(ArithmeticError, match="unresolved"):
        panel.table(mat, geom, projection=lambda r: np.ones(len(r)))


def test_unresolved_positive_tail_fails():
    def trial(count):
        return count, np.ones(count), np.ones(count)

    with pytest.raises(ArithmeticError, match="unresolved"):
        cv.refine(trial, (2, 4, 8, 16))


def test_repeated_eigenspace_accepts_an_arbitrary_rotation():
    rotation = np.array([[3., 4.], [-4., 3.]]) / 5
    rows = np.array([[1., -2., 3.], [-4., 5., 0.]])
    baseline = cv.response([1., 1.], rows, 2.)
    rotated = cv.response([1., 1.], rotation @ rows, 2.)
    assert np.max(cv.errors(baseline, rotated)) < 1.e-14


def test_pulse_work_agrees_with_time_integral():
    hz = np.array([70., 130., 299., 550.])
    trace = np.array([1., 2., 3., -4.])
    rate = 2 * np.pi * 70.
    work = cv.response(hz, trace, rate).work[:, 0, 0]
    u, weight = np.polynomial.legendre.leggauss(96)
    for i, duration in enumerate([1 / 70., 1 / 280.]):
        time = duration * (1 + u) / 2
        force = np.sin(np.pi * time / duration)**2
        phase = np.exp(2j * np.pi * hz[:, None] * time)
        impulse = phase @ (weight * force) * duration / 2
        expected = .5 * np.linalg.norm(impulse * trace)**2
        assert work[i] == pytest.approx(expected, rel=1.e-12)


def _panel():
    mat = resolve_si_material("steel")
    dims = (.15, .07, .001)
    mass = mat.density_kg_m3 * np.prod(dims)
    ports = tuple(PortSpec(str(x), "point", (x, .02, 0.),
                           cell_m=(.02, .02)) for x in (-.05, .05))
    model = free_panel.basis(mat, dims, mass, ports)
    large = free_panel.solve(mat, dims, mass, model.order + 6)
    return model, large, mass, ports


def test_free_field_nullspace_and_unrestrained_edge():
    model, large, _, _ = _panel()
    n = model.order
    k = free_panel.stiffness(resolve_si_material("steel"), model.dims, n)
    assert np.all(k[[0, 1, n]] == 0)
    assert len(model.hz) == n**2 - 3
    assert model.hz.min() > 0
    assert np.linalg.norm(model.cell((.075, 0.))[:3]) > 1.
    # Principal angles from direct physical-space mass integrals.
    q, w = np.polynomial.legendre.leggauss(large.order + 1)
    x, y = np.meshgrid(q * .075, q * .035)
    points = np.column_stack((x.ravel(), y.ravel()))
    small = model.sample(points)[:, :6]
    reference = large.sample(points)[:, :6]
    gram = small.T @ (np.outer(w, w).reshape(-1, 1) * reference) / 4
    assert np.linalg.svd(gram, compute_uv=False)[-1] > .99999


def _supported(model, mass, ports, rate):
    traces = np.array([model.port(p) for p in ports]).T / np.sqrt(mass)
    # Attach a physical spring to the second port in both elastic spaces.
    k = np.diag((2 * np.pi * model.hz)**2)
    k += 1.e5 * np.outer(traces[:, 1], traces[:, 1])
    values, vectors = np.linalg.eigh(k)
    return cv.response(np.sqrt(values) / (2 * np.pi),
                       vectors.T @ traces, rate)


def test_coupled_port_transfer_and_short_pulse_sensitivity():
    model, high, mass, ports = _panel()
    rate = 2 * np.pi * model.hz[0]

    def residual(speed):
        return cv.errors(_supported(model, mass, ports, speed),
                         _supported(high, mass, ports, speed))

    assert np.max(residual(rate)) < .02
    # Extrapolating to an unresolved load can violate the work tolerance.
    assert residual(100 * rate)[2] > .02


def test_disk_footprint_matches_independent_polar_rule():
    modes = free_disk.free_modes(.3, 12)
    point = (.86, .3)
    cell = (.35, .35)
    actual = free_disk.pickup(modes, point, 1., cell)
    u, w = np.polynomial.legendre.leggauss(44)
    theta = np.arange(128) * (2 * np.pi / 128)
    r = .5 * (u + 1)
    xy = np.outer(r, np.exp(1j * theta)).ravel()
    q = np.column_stack((xy.real, xy.imag))
    distance = np.sum((q - point)**2, axis=1)
    weights = np.repeat(w * r, len(theta))
    weights *= np.exp(-6 * distance / np.prod(cell))
    values = [mode.value(q) @ weights / weights.sum() for mode in modes]
    np.testing.assert_allclose(actual, values, atol=1.e-11)


def test_disk_reference_has_no_256_ceiling():
    modes = free_disk.free_modes(.3, 260)
    assert len(modes) >= 259
    assert modes[-1].sine or modes[-1].order == 0


def test_modal_projection_matches_diagonal_of_full_transfer():
    table = [(400., .3), (2600., .17), (10400., .9)]

    def shape(index, points):
        return np.sin((index + 1) * (points[:, 0] + .8))

    rows = [(i, 0, f, m) for i, (f, m) in enumerate(table)]
    plate = PlateAperture((.1, .03, .001), rows,
                          lambda q, i, _: shape(i, q))
    surface = SurfaceAperture(*plate._grid, table, shape)
    for aperture in (plate, surface):
        full = np.array([aperture.gain_at(hz) for hz, _ in table])
        np.testing.assert_allclose(aperture.gain_modal(), np.diag(full))

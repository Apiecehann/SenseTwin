"""Rigid cavity spectrum, normalization and boundary energy exchange."""

from itertools import permutations, product

import numpy as np
import pytest
from scipy.linalg import eigh

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, RHO_AIR
from sensetwin.sensors.audio.pbr_engine.physics.cavity_fem import (
    TrianglePatch, _boundary, _matrices, tetra_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState, Rectangle, box_modes,
)

SIZE = (2, 1, 0.5)
PATCHES = (
    Rectangle("wall", (0, 0, 0), (0, 1, .5)),
    Rectangle("aperture", (2, 0, 0), (2, .5, .5)),
)


def _grid(n):
    steps = np.array([2 * n, n, n])
    shape = tuple(steps + 1)
    vertices = np.indices(shape).reshape(3, -1).T * SIZE / steps
    origin = np.array(list(product(*map(range, steps))))
    cells = []
    for order in permutations(range(3)):
        path = np.eye(3, dtype=int)[list(order)].cumsum(axis=0)
        local = np.vstack([np.zeros(3, int), path])
        corners = origin[:, None, :] + local
        cells.extend(np.ravel_multi_index(corners.T, shape).T)
    return vertices, np.array(cells)


def _mesh(n):
    vertices, cells = _grid(n)
    faces = np.array(list(_boundary(cells)))
    points = vertices[faces]
    left = faces[np.all(points[:, :, 0] == 0, axis=1)]
    right = faces[np.all(points[:, :, 0] == 2, axis=1)]
    half = right[np.all(vertices[right, 1] <= .5, axis=1)]
    patches = TrianglePatch("wall", left), TrianglePatch("aperture", half)
    return tetra_modes(vertices, cells, 150, patches)


def test_equal_volume_shape():
    cube = Rectangle("wall", (0, 0, 0), (0, 1, 1))
    square = box_modes((1, 1, 1), 180, [cube])
    long = box_modes(SIZE, 150, PATCHES)
    assert square.mean[0, 0] == long.mean[0, 0] == 1
    assert square.omega[1] == 2 * long.omega[1]
    assert long.omega[1] == pytest.approx(np.pi * C_AIR / 2)
    expected = np.sqrt(2) * np.array([1, -1])
    np.testing.assert_allclose(long.mean[:, 1], expected)


def test_consistent_mass():
    points, cells = _grid(2)
    k, m = _matrices(points, cells)
    _, shapes = eigh(k, m)
    assert m.sum() == pytest.approx(1)
    gram = shapes.T @ m @ shapes
    np.testing.assert_allclose(gram, np.eye(len(points)), atol=1e-13)


def test_refinement():
    exact = box_modes(SIZE, 150, PATCHES)
    coarse, fine = _mesh(2), _mesh(4)
    errors = np.array([coarse.omega[1], fine.omega[1]]) / exact.omega[1] - 1
    assert 0 < errors[1] < errors[0] / 3
    assert errors[1] < .01
    np.testing.assert_allclose(fine.area_m2, exact.area_m2)
    np.testing.assert_allclose(abs(fine.mean), abs(exact.mean), rtol=.03)
    assert np.prod(fine.mean[:, 1]) < 0


@pytest.fixture(params=["analytic", "mesh"])
def bank(request):
    if request.param == "analytic":
        return box_modes(SIZE, 400, PATCHES)
    return _mesh(2)


def _stream(state, speeds):
    return np.array([state.advance(v, 1 / 48000) for v in speeds])


def test_work_and_prefix(bank):
    state = CavityState(bank)
    v = np.random.default_rng(1).normal(size=(512, 2))
    p = _stream(state, v)
    live = CavityState(bank)
    np.testing.assert_array_equal(_stream(live, v[:100]), p[:100])
    np.testing.assert_array_equal(_stream(live, v[100:]), p[100:])
    work = np.sum(p * v * bank.area_m2) / 48000
    assert state.energy_j == pytest.approx(work, rel=1e-12)
    _stream(state, 0 * v)
    assert state.energy_j == pytest.approx(work, rel=1e-12)


def test_volume_flow_reciprocity(bank):
    v = np.zeros((100, 2))
    v[0, 0] = 1
    forward = _stream(CavityState(bank), v / bank.area_m2)
    reverse = _stream(CavityState(bank), v[:, ::-1] / bank.area_m2)
    np.testing.assert_allclose(forward[:, 1], reverse[:, 0], atol=1e-12)


def test_single_compliance():
    bank = box_modes(SIZE, 50, PATCHES)
    pressure = CavityState(bank).advance([1, 0], .001)
    expected = RHO_AIR * C_AIR**2 * .5 * .001 / 2
    np.testing.assert_allclose(pressure, expected)


def test_helmholtz_neck():
    bank = box_modes(SIZE, 50, PATCHES[1:])
    state = CavityState(bank)
    area = bank.area_m2.item()
    length = 1.
    mass = RHO_AIR * area * length
    omega = C_AIR * np.sqrt(area / (np.prod(SIZE) * length))
    dt = 1 / 48000
    v = 1.
    for _ in range(800):
        offset, z = state.reaction(dt)
        inertia = 2 * mass / dt
        mean = (inertia * v - offset.item()) / (inertia + z.item())
        p = state.advance([mean], dt)
        np.testing.assert_allclose(p * area, offset + z[:, 0] * mean)
        v = 2 * mean - v
    total = state.energy_j + 0.5 * mass * v**2
    assert total == pytest.approx(0.5 * mass, rel=1e-12)
    assert v == pytest.approx(np.cos(omega * dt * 800), abs=4e-6)


def test_missing_evidence(bank):
    state = CavityState(bank)
    with pytest.raises(ValueError):
        state.advance([1], .01)
    with pytest.raises(ValueError):
        state.advance([0, np.nan], .01)
    assert state.energy_j == 0


def test_invalid_boundary():
    with pytest.raises(ValueError):
        box_modes(SIZE, 150, PATCHES * 2)
    with pytest.raises(ValueError):
        tetra_modes(*_grid(2), 150, [TrianglePatch("wall", [[0, 1, 2]])])
    with pytest.raises(ValueError):
        box_modes(SIZE, 150, [])

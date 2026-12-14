"""Body-listener diagonal parity, lifecycle and kernel bounds."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import PI
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics import radiation_diagonal
from sensetwin.sensors.audio.pbr_engine.physics import radiation_track
from sensetwin.sensors.audio.pbr_engine.physics import radiation_track_blocks
from sensetwin.sensors.audio.pbr_engine.physics import aperture_pose
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.drive_calibration import (
    GroupedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_wall import (
    WallAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource, BodyRadiationGroup, BodyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.rail import (
    _wall_basis, _wall_modes, _wall_stiffness,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    CircularPlateAperture, PlateAperture, PresetAperture, SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_diagonal import (
    _ProjectionCache, _plan_bytes, project_aperture_diagonal_track,
)

_FREQUENCIES = np.array([180.0, 720.0, 0.0])
def _plate():
    return PlateAperture(
        (0.24, 0.16), [(1, 1, 180.0, 0.4), (1, 2, 720.0, 0.7),
                       (2, 1, 0.0, 0.9)],
        lambda points, m, n: np.cos(PI * points[:, 0] / 0.24)
        * np.cos(m * n * PI * points[:, 1] / 0.16),
        sides=((0.0, 1.0), (-0.006, -0.8)),
        position=(0.1, 0.0, 0.2), normal=(0.0, 0.0, 1.0),
    )

def _aperture(kind):
    if kind == "plate":
        return _plate()
    if kind == "circular":
        return CircularPlateAperture(
            0.12, [(180.0, 0.4), (720.0, 0.7), (0.0, 0.9)],
            lambda index, ratio: (index + 1) * ratio,
            sides=((0.0, 1.0), (-0.006, -0.8)),
        )
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                       [0.0, 0.08, 0.0]])
    return SurfaceAperture(
        points, np.array([0.2, 0.3, 0.4]),
        [(180.0, 0.4), (720.0, 0.7), (0.0, 0.9)],
        lambda index, values: (index + 1) * (1.0 + values[:, 0]),
        sides=((0.0, 1.0), (-0.006, -0.8)),
    )

def _track(count=5):
    times = np.arange(count) / 1000.0
    receivers = np.column_stack((
        0.23 + 20.0 * times, np.full(count, -0.17),
        np.full(count, 0.94)))

    def moving(values):
        x = np.interp(values, times, receivers[:, 0])
        return np.stack((x, np.full_like(x, -0.17),
                         np.full_like(x, 0.94)), axis=-1)

    return receivers, moving

def _expected(aperture, frequencies, receivers, receiver_at, sample_rate):
    full = radiation_track.project_aperture_track(
        aperture, frequencies, receivers, receiver_at, sample_rate)
    indices = np.arange(len(frequencies))
    return full[indices, :, indices]

@pytest.mark.parametrize("kind", ["plate", "circular", "surface"])
def test_diagonal_matches_complete_moving_projection(kind):
    aperture = _aperture(kind)
    receivers, moving = _track()
    actual = project_aperture_diagonal_track(
        aperture, _FREQUENCIES, receivers, moving, 1000.0)
    assert actual.shape == (3, 5)
    np.testing.assert_allclose(actual, _expected(
        aperture, _FREQUENCIES, receivers, moving, 1000.0),
        rtol=2.0e-13, atol=1.0e-14)

def _wall():
    material = resolve_si_material("hardwood")
    geometry = BodyGeometrySpec(
        material.name, "fixed_wall", 0.05, (0.2, 0.3, 0.004), 0.004,
        "fixed_static",
    )
    basis = _wall_basis(geometry)
    stiffness, inertia, _, _ = _wall_stiffness(material, geometry, basis)
    frequencies, modes = _wall_modes(stiffness, inertia, basis.order)
    return WallAperture(geometry, basis, frequencies[:3], modes[:, :3])

def test_wall_diagonal_matches_complete_moving_projection():
    receivers, moving = _track()
    actual = project_aperture_diagonal_track(
        _wall(), _FREQUENCIES, receivers, moving, 1000.0)
    np.testing.assert_allclose(actual, _expected(
        _wall(), _FREQUENCIES, receivers, moving, 1000.0),
        rtol=2.0e-13, atol=1.0e-14)

def test_boundary_coordinates_and_grouped_recurse():
    plate = _plate()
    receivers, moving = _track()
    expected = _expected(plate, _FREQUENCIES, receivers, moving, 1000.0)
    boundary = BoundaryAperture(plate, plate)
    coordinates = _Coordinates([plate], plate)
    grouped = GroupedAperture([([2, 0, 1], plate)], 4)
    doubled = np.tile(_FREQUENCIES, 2)
    for wrapper in (boundary, coordinates):
        actual = project_aperture_diagonal_track(
            wrapper, doubled, receivers, moving, 1000.0)
        np.testing.assert_allclose(actual, np.concatenate(
            (expected, expected), axis=0), rtol=2.0e-13, atol=1.0e-14)
    actual = project_aperture_diagonal_track(
        grouped, _FREQUENCIES, receivers, moving, 1000.0)
    np.testing.assert_allclose(actual, _expected(
        grouped, _FREQUENCIES, receivers, moving, 1000.0), rtol=2.0e-13)

def test_frame_and_posed_fall_back_to_complete_projection():
    receivers, moving = _track()
    frame = object.__new__(FrameAperture)
    frame.surface = _plate()
    frame.inverse = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.5],
                              [0.2, 0.0, 1.0]])
    posed = aperture_pose.PosedAperture(
        _plate(), np.eye(3), np.array([0.2, -0.1, 0.05]),
        np.array([0.23, -0.17, 0.94]), _FREQUENCIES)
    for aperture in (frame, posed):
        actual = project_aperture_diagonal_track(
            aperture, _FREQUENCIES, receivers, moving, 1000.0)
        np.testing.assert_allclose(actual, _expected(
            aperture, _FREQUENCIES, receivers, moving, 1000.0),
            rtol=2.0e-13, atol=1.0e-14)

def test_body_diagonal_preserves_mass_canonicalization_and_order():
    aperture = _plate()
    receivers, moving = _track()
    group = BodyRadiationGroup(
        aperture, (2, 0, 1), _FREQUENCIES, (0.4, 0.7, 0.9),
        canonicalize=True)
    source = BodyRadiationSource((group,), 3, scale=2.0)
    expected = _expected(aperture, _FREQUENCIES, receivers, moving, 1000.0)
    expected = 1j * expected.conj() * np.sqrt(group.masses)[:, None]
    np.testing.assert_allclose(source.gain_track(
        receivers, moving, 1000.0)[[2, 0, 1]],
        2.0 * expected,
        rtol=2.0e-13, atol=1.0e-14)

def test_chunking_and_kernel_bounds(monkeypatch):
    receivers, moving = _track()
    expected = project_aperture_diagonal_track(
        _plate(), _FREQUENCIES, receivers, moving, 1000.0)
    seen = []
    original = radiation_diagonal.propagation_kernel

    def bounded(distance, frequency, phase):
        seen.append(distance.size * frequency.size)
        return original(distance, frequency, phase)

    monkeypatch.setattr(radiation_diagonal, "propagation_kernel", bounded)
    monkeypatch.setattr(radiation_diagonal, "_MAX_KERNEL_ELEMENTS", 8)
    monkeypatch.setattr(radiation_track_blocks, "_MAX_KERNEL_ELEMENTS", 8)
    monkeypatch.setattr(radiation_track_blocks, "_MAX_NODE_BLOCK", 2)
    actual = project_aperture_diagonal_track(
        _plate(), _FREQUENCIES, receivers, moving, 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=1.0e-14)
    assert seen and max(seen) <= 8

def test_empty_and_error_semantics_match_complete_projection():
    receivers, moving = _track()
    empty = project_aperture_diagonal_track(
        _plate(), [], receivers, moving, 1000.0)
    assert empty.shape == (0, 5)
    no_samples = project_aperture_diagonal_track(
        _plate(), _FREQUENCIES, receivers[:0], moving, 1000.0)
    assert no_samples.shape == (3, 0)
    errors = [([np.nan], receivers, moving, 1000.0),
              (_FREQUENCIES, np.zeros(3), moving, 1000.0),
              (_FREQUENCIES, receivers, None, 1000.0),
              (_FREQUENCIES, receivers, moving, 0.0)]
    for frequencies, positions, sampler, rate in errors:
        with pytest.raises(ValueError):
            project_aperture_diagonal_track(
                _plate(), frequencies, positions, sampler, rate)
    with pytest.raises(ValueError, match="PresetAperture"):
        project_aperture_diagonal_track(
            PresetAperture([180.0], [1.0]), _FREQUENCIES,
            receivers, moving, 1000.0)
    with pytest.raises(ValueError, match="nonzero distance"):
        project_aperture_diagonal_track(
            _aperture("surface"), _FREQUENCIES,
            np.zeros((1, 3)), lambda times: np.zeros((1, 3)), 1000.0)

def test_prepared_surfaces_are_cached_readonly_per_body(monkeypatch):
    receivers, moving = _track()
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    source = BodyRadiationSource((group,), 3)
    calls = []
    original = radiation_diagonal._surfaces

    def counted(aperture, frequencies):
        calls.append(id(aperture))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_surfaces", counted)
    source.gain_track(receivers, moving, 1000.0)
    source.gain_track(receivers, moving, 1000.0)
    assert calls == [id(aperture)]
    plan = next(iter(source._diagonal_projection._plans.values()))
    for surface in plan.surfaces:
        arrays = (surface.points, surface.weights, surface.modes)
        assert all(not array.flags.writeable for array in arrays)
    other = source.with_scale(2.0)
    other.gain_track(receivers, moving, 1000.0)
    assert calls == [id(aperture), id(aperture)]

def test_fixed_bank_hits_and_dynamic_frequencies_are_not_retained(monkeypatch):
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    cache = _ProjectionCache((group,))
    calls = []
    original = radiation_diagonal._prepare

    def counted(aperture, frequencies):
        calls.append(tuple(frequencies))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_prepare", counted)
    receivers, moving = _track(2)
    fixed = cache.project(
        aperture, list(_FREQUENCIES), receivers, moving, 1000.)
    dynamic = cache.project(
        aperture, [181., 721., 1.], receivers, moving, 1000.)
    again = cache.project(
        aperture, np.array(_FREQUENCIES), receivers, moving, 1000.)
    np.testing.assert_array_equal(fixed, again)
    assert dynamic.shape == fixed.shape
    assert len(calls) == 1
    assert len(cache._plans) == 1


def test_plan_count_budget_evicts_without_changing_results():
    apertures = [_plate(), _plate()]
    groups = [BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                                 (0.4, 0.7, 0.9)) for aperture in apertures]
    cache = _ProjectionCache(groups, max_entries=1)
    receivers, moving = _track(2)
    first = cache.project(apertures[0], _FREQUENCIES, receivers, moving, 1000.)
    assert len(cache._plans) == 1
    assert cache._key(apertures[0], _FREQUENCIES) in cache._plans
    assert cache._key(apertures[1], _FREQUENCIES) not in cache._plans
    expected = _expected(apertures[0], _FREQUENCIES, receivers, moving, 1000.)
    np.testing.assert_allclose(first, expected, rtol=2.e-13, atol=1.e-14)


def test_plan_byte_budget_evicts_and_oversized_plan_is_temporary(monkeypatch):
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    prepared = radiation_diagonal._prepare(aperture, _FREQUENCIES)
    budget = _plan_bytes(prepared) + 8 * len(_FREQUENCIES)
    calls = []
    original = radiation_diagonal._prepare

    def counted(aperture, frequencies):
        calls.append(tuple(frequencies))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_prepare", counted)
    bounded = _ProjectionCache((group,), max_bytes=budget)
    assert len(bounded._plans) == 1
    assert bounded._bytes == budget
    receivers, moving = _track(2)
    bounded.project(aperture, _FREQUENCIES, receivers, moving, 1000.)
    assert len(calls) == 1
    bounded.clear()
    bounded.clear()
    assert bounded._bytes == 0 and not bounded._plans
    other = _plate()
    other_group = BodyRadiationGroup(other, (0, 1, 2), _FREQUENCIES,
                                     (0.4, 0.7, 0.9))
    evicting = _ProjectionCache((group, other_group), max_bytes=budget)
    assert evicting._key(aperture, _FREQUENCIES) not in evicting._plans
    assert evicting._key(other, _FREQUENCIES) in evicting._plans
    before = len(calls)
    temporary = _ProjectionCache((group,), max_bytes=1)
    for _ in range(2):
        actual = temporary.project(
            aperture, _FREQUENCIES, receivers, moving, 1000.)
        np.testing.assert_allclose(actual, _expected(
            aperture, _FREQUENCIES, receivers, moving, 1000.),
            rtol=2.e-13, atol=1.e-14)
    assert len(calls) == before + 3 and not temporary._plans


def test_body_cache_clear_releases_lifetime_and_rebuilds(monkeypatch):
    aperture = _plate()
    group = BodyRadiationGroup(aperture, (0, 1, 2), _FREQUENCIES,
                               (0.4, 0.7, 0.9))
    source = BodyRadiationSource((group,), 3)
    calls = []
    original = radiation_diagonal._surfaces

    def counted(aperture, frequencies):
        calls.append(id(aperture))
        return original(aperture, frequencies)

    monkeypatch.setattr(radiation_diagonal, "_surfaces", counted)
    receivers, moving = _track(2)
    first = source.gain_track(receivers, moving, 1000.)
    source.clear_cache()
    source.clear_cache()
    assert "_diagonal_projection" not in source.__dict__
    np.testing.assert_array_equal(
        first, source.gain_track(receivers, moving, 1000.))
    assert calls == [id(aperture), id(aperture)]


def test_assembly_keeps_complete_coherent_projection():
    aperture = _plate()
    receivers, moving = _track()
    block = np.array([[1., .2, 0.], [0., 1., .3], [.4, 0., 1.]])
    source = AssemblyRadiationSource(
        (aperture,), {}, (block,), _FREQUENCIES,
        (np.zeros(3),), (None,), 3)
    full = radiation_track.project_aperture_track(
        aperture, _FREQUENCIES, receivers, moving, 1000.0)
    expected = np.einsum("fsc,cf->fs", full, block)
    np.testing.assert_allclose(source.gain_track(
        receivers, moving, 1000.0), expected, rtol=2.0e-13, atol=1.0e-14)

def _matching_projection_outputs(count):
    frequencies = np.linspace(100.0, 1000.0, count)
    points = np.zeros((16, 3))
    points[:, 0] = np.linspace(-0.1, 0.1, 16)
    aperture = SurfaceAperture(
        points, np.full(16, 0.2 / 16), [(hz, 0.03) for hz in frequencies],
        lambda index, values: np.cos((index + 1) * PI * values[:, 0] / 0.2))
    receivers, moving = _track(21600)
    diagonal = project_aperture_diagonal_track(
        aperture, frequencies, receivers, moving, 1000.0)
    full = radiation_track.project_aperture_track(
        aperture, frequencies, receivers, moving, 1000.0)
    indices = np.arange(count)
    return diagonal, full[indices, :, indices]


@pytest.mark.parametrize("count", [37, 51])
def test_diagonal_matches_complete_projection_values_and_shape(count):
    diagonal, full_diagonal = _matching_projection_outputs(count)
    assert diagonal.shape == full_diagonal.shape
    np.testing.assert_allclose(
        diagonal, full_diagonal, rtol=2.0e-13, atol=1.0e-14)

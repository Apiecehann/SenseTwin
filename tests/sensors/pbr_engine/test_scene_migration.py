"""Every shape's scene move matches its recorded bank fingerprint."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from body_cases import CASES, RAIL
from scene_records import AFTER, BEFORE, REASON, REPAY, fingerprint
from sensetwin.sensors.audio.pbr_engine.core.flow import StageFinished
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    BodyResonatorState, compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.pipeline import (
    _stage_body_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.stages import (
    _stage_geometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.body.radiators import (
    _stage_mode_radiation, _stage_radiation_terms, _stage_resistance,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    body_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.body_scene import (
    BodyContext,
    contact_points,
)

_FLOATS = (
    "first_hz", "last_hz", "first_mass", "max_rt60", "pickup_max",
    "gain_max",
)


def _bank(shape: str):
    geom = CASES[shape]
    return compile_body_resonator(resolve_si_material(geom.material), geom)


def _context(shape):
    geom = CASES[shape]
    return BodyContext(
        geom=geom, mat=resolve_si_material(geom.material),
        points=contact_points(geom, None), resolved_contact=False)


def _historical_projection(shape):
    """Use the original family counts before normalizing total pickup."""
    state = _historical_state(shape)
    return _historical_bank(state, shape)


def _historical_bank(state, shape):
    quota = AFTER[shape]["labels"].copy()
    state.modes = _legacy_rows(state.modes, quota)
    state.labels = tuple(row.label for row in state.modes)
    _stage_mode_radiation(state)
    _stage_radiation_terms(state)
    with pytest.raises(StageFinished) as finished:
        _stage_resistance(state)
    return finished.value.result


def _legacy_rows(rows, quota):
    kept = []
    for row in rows:
        if quota[row.label]:
            kept.append(row)
            quota[row.label] -= 1
    return kept


@pytest.mark.parametrize("shape", [
    "solid_block", "solid_sphere", "thin_bowl_shell",
])
def test_complete_bank_includes_ultrasonic_branches(shape):
    bank = _bank(shape)
    high = bank.frequency_hz > 20_000.
    assert high.sum() > 1
    assert np.any(~high)
    assert np.any(bank.radiation_resistance[high] > 0.)
    assert np.any(bank.per_event_pickup_gains[:, high])


@pytest.mark.parametrize("shape", sorted(CASES))
def test_full_body_preserves_the_scene_spectrum(shape):
    context = _context(shape)
    scene = compile_assembly(body_scene.body_spec(context))
    bank = _bank(shape)
    np.testing.assert_array_equal(bank.frequency_hz, scene.bank.frequency_hz)
    assert scene.diagnostics.truncated_fraction == 0.
    assert np.all(bank.mass_kg > 0.)
    assert np.all(bank.rt60_s > 0.)
    assert np.all(np.isfinite(bank.radiation_gain))
    assert np.max(np.abs(bank.per_event_pickup_gains)) > 0.
    np.testing.assert_allclose(
        bank.rt60_s * np.pi * bank.frequency_hz * bank.loss_eta,
        np.log(1000.), rtol=1.e-12)


def test_sphere_orders_are_contiguous_across_the_audio_band():
    shape = "solid_sphere"
    bank = _bank(shape)
    geom = CASES[shape]
    mat = resolve_si_material(geom.material)
    speed = mat.wave_speed_m_s / np.sqrt(2 * (1 + mat.poisson))
    n = np.arange(len(bank.labels)) + 2
    hz = speed * np.sqrt((n - 1) * (n + 2)) / (2 * np.pi * geom.radius_m)
    np.testing.assert_allclose(bank.frequency_hz, hz, rtol=1.e-12)


def test_bowl_keeps_both_polarizations_at_each_ring_order():
    shape = "thin_bowl_shell"
    bank = _bank(shape)
    count = bank.labels.count("shell")
    assert count == bank.labels.count("axial_shell")
    radius, height, gauge = CASES[shape].dims_m
    mat = resolve_si_material(CASES[shape].material)
    scale = mat.wave_speed_m_s / (2 * np.pi * radius)
    flex = gauge / radius / np.sqrt(12 * (1 - mat.poisson**2))
    n = np.arange(count) + 2
    ring = scale * flex * n * (n**2 - 1) / np.sqrt(n**2 + 1)
    k = (np.pi * radius / height)**2
    axial = scale * np.hypot(flex * (k + n**2), k / (k + n**2))
    labels = np.array(bank.labels)
    np.testing.assert_allclose(bank.frequency_hz[labels == "shell"], ring)
    np.testing.assert_allclose(
        bank.frequency_hz[labels == "axial_shell"], np.sort(axial))


def _assert_fingerprint(actual: dict, expected: dict) -> None:
    assert actual["modes"] == expected["modes"]
    assert actual["labels"] == expected["labels"]
    for key in _FLOATS:
        assert actual[key] == pytest.approx(
            expected[key], rel=1.0e-6, abs=1.0e-12
        ), key


@pytest.mark.parametrize("shape", [
    "solid_sphere", "thin_bowl_shell", "stair_tread", "wire_rack",
    "solid_cylinder",
])
def test_original_families_match_recorded_projection(shape):
    bank = _historical_projection(shape)
    _assert_fingerprint(fingerprint(bank), AFTER[shape])


@pytest.mark.parametrize("shape", [
    "flat_plate", "flat_table", "orthotropic_plate", "isotropic_plate",
    "closed_hollow_box",
])
def test_historical_panel_basis_preserves_fingerprint(shape, monkeypatch):
    spec = body_scene.body_spec(_context(shape))
    count = 6 if shape == "closed_hollow_box" else 12
    elements = tuple(
        replace(e, max_modes=count) if e.kind == "plate" else e
        for e in spec.elements)
    original = replace(spec, elements=elements)
    monkeypatch.setattr(body_scene, "body_spec", lambda _: original)
    _assert_fingerprint(fingerprint(_bank(shape)), AFTER[shape])


def _original_wall(geom, mat, points):
    from sensetwin.sensors.audio.pbr_engine.physics.modal import rail

    basis = rail._wall_basis(geom, 6)
    k, mass, bend, _ = rail._wall_stiffness(mat, geom, basis)
    hz, modes = rail._wall_modes(k, mass, 6)
    drive = rail._wall_drive(basis, modes, points, 0.)
    return basis, bend, hz, modes, drive


def test_historical_wall_point_drive(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics.graph import element_wall

    shape = "fixed_wall"
    spec = body_scene.body_spec(_context(shape))
    element = replace(spec.elements[0], max_modes=12)
    original = replace(spec, name="historical_wall", elements=(element,))
    monkeypatch.setattr(element_wall, "wall_solution", _original_wall)
    monkeypatch.setattr(body_scene, "body_spec", lambda _: original)
    _assert_fingerprint(fingerprint(_bank(shape)), AFTER[shape])


def test_historical_vessel_ring_and_disk(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        element_circular_plate as disk,
    )

    shape = "open_cyl_vessel"
    spec = body_scene.body_spec(_context(shape))
    wall, floor, air, foot = spec.elements
    original = replace(spec, name="historical_vessel", elements=(
        replace(wall, max_modes=10),
        replace(floor, max_modes=2, rim_orders=tuple(range(2, 7))),
        air, replace(foot, max_modes=1)))
    roots = np.array([4.98, 13.94])
    monkeypatch.setattr(disk, "radial_stiffness",
                        lambda *_: np.diag(roots**2))
    monkeypatch.setattr(body_scene, "body_spec", lambda _: original)
    _assert_fingerprint(fingerprint(_bank(shape)), AFTER[shape])


def _historical_state(shape):
    geom = CASES[shape]
    state = BodyResonatorState(
        resolve_si_material(geom.material), geom, None, None, None,
        False, None, 1., None)
    _stage_geometry(state)
    _stage_body_modes(state)
    return state


def test_historical_porous_frame():
    shape = "porous_mat"
    state = _historical_state(shape)
    first = state.modes[0]
    state.modes = [
        first._replace(hz=first.hz * np.sqrt(i), mass=first.mass / i,
                       weight=1 / i)
        for i in range(1, 5)]
    bank = _historical_bank(state, shape)
    _assert_fingerprint(fingerprint(bank), AFTER[shape])


def _historical_weyl(state):
    # The archived finite-size mobility fit used 18 quadrature points.
    lengths = np.array(state.geom.dims_m)
    start = state.modes[0].hz
    grid = np.linspace(start, np.hypot(5800., start), 128)
    q = grid / (state.mat.wave_speed_m_s * np.sqrt(min(state.shear_axes)))
    count = (sum(lengths) * q
             + sum(lengths * np.roll(lengths, 1)) * np.pi * q**2
             + 4 * np.pi / 3 * np.prod(lengths) * q**3)
    i = np.arange(18)
    quantile = (i + .25 + .5 * np.mod((i + 1) * np.sqrt(2), 1)) / len(i)
    return np.interp(count[0] + quantile * np.ptp(count), count, grid)


def test_historical_block_continuum():
    from sensetwin.sensors.audio.pbr_engine.physics.faces import block

    shape = "solid_block"
    state = _historical_state(shape)
    first = state.modes[0]
    dims = state.geom.dims_m[:2]
    for i, hz in enumerate(_historical_weyl(state)):
        face = block(dims, "bend", (i,))
        state.modes.append(first._replace(
            label="weyl", face=face, hz=hz, weight=1 / (1 + (hz / 5800)**4)))
    state.modes.sort(key=lambda row: row.hz)
    bank = _historical_bank(state, shape)
    _assert_fingerprint(fingerprint(bank), AFTER[shape])


def test_every_after_entry_is_a_recorded_decision():
    for shape, after in AFTER.items():
        assert shape in BEFORE
        if after == BEFORE[shape]:
            continue
        assert REASON.get(shape), shape
        assert REPAY.get(shape) == "S2", shape


def test_the_rail_slab_scene_no_longer_grounds_its_own_lines():
    """A rail slab is carried by its fixture, so its scene states the lines
    and no foundation: the group's line contact is the only support."""
    mat = resolve_si_material(RAIL.material)
    context = BodyContext(
        geom=RAIL, mat=mat, points=contact_points(RAIL, None),
        resolved_contact=True,
    )
    rule = body_scene.match_rule(context)
    assert rule.name == "rail_supported"
    spec = body_scene.body_spec(context)
    assert not spec.junctions
    assert spec.name == "rail_supported"
    bank = compile_assembly(spec).bank
    assert bank.frequency_hz.size > 0
    assert np.all(np.isfinite(bank.frequency_hz))

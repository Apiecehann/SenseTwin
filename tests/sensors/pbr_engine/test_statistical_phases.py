"""Independent statistical event streams add in expected power."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.render import granular
from sensetwin.sensors.audio.pbr_engine.render.granular import GranularMixin
from sensetwin.sensors.audio.pbr_engine.render.kernels import track_bed, tracks
from sensetwin.sensors.audio.pbr_engine.core.constants import AIR_IMPEDANCE
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.grain_impact import (
    grain_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.phases import (
    event_phases,
)


def _track(seed):
    grain = resolve_si_material("stone")
    wall = resolve_si_material("ceramic")
    events = [DiscreteStrikeEvent(0.01, 0.001, v_impact_m_s=0.5)]
    return grain_impacts(
        events, round(0.1 * SR), SR, grain, wall, 0.2, 0.01, 1.0,
        1.0, 0.001, phase_seed=seed,
    )


def test_event_phases_are_unit_magnitude_and_zero_mean():
    phases = event_phases(17, 4096)
    assert np.all(np.abs(phases) == 1.0)
    assert abs(float(np.mean(phases))) < 0.05


def test_independent_tracks_have_additive_expected_energy():
    first = _track(1)
    second = _track(2)
    energies = []
    for left in (first, -first):
        for right in (second, -second):
            energies.append(float(np.sum((left + right) ** 2)))
    expected = np.sum(first ** 2) + np.sum(second ** 2)
    assert np.mean(energies) == pytest.approx(expected, rel=1.0e-12)


def test_one_statistical_track_preserves_its_energy():
    track = _track(3)
    inverted = _track(3)
    assert np.sum(track ** 2) == pytest.approx(np.sum(inverted ** 2))
    assert np.all(np.abs(track) == np.abs(inverted))


def _render_statistical_tracks(monkeypatch, first, second, submode):
    n = len(first)
    obs = CausalSceneObservation(
        "granular_flow", n / SR, n, 0, granular_submode=submode)
    monkeypatch.setattr(granular, "render_grains", lambda *args: (
        first, second, {}))
    fluid_scale = np.sqrt(AIR_IMPEDANCE / (4 * np.pi))
    harness = type("Harness", (GranularMixin,), {
        "shear_source": 0.0,
        "bubble_source": 0.0,
        "_container_contact": lambda self, *args: np.zeros(n),
        "_call_fluid_c": lambda self, **kw: first.copy() / fluid_scale,
        "_water_entry": lambda self, *args: np.zeros(n),
    })
    if submode == "water_plunge":
        monkeypatch.setattr(granular, "grain_impacts", lambda *args, **kw: (
            second.copy()))
    output, meta = harness()._render_granular_flow(obs)
    actual = (output.astype(float)**2).sum() * 4 * np.pi / (AIR_IMPEDANCE * SR)
    assert meta["pressure_budget"]["source_reference_energy_j"] == (
        pytest.approx(actual, abs=1.e-25))
    return output


@pytest.mark.parametrize("submode", ["mineral_pour", "water_plunge"])
@pytest.mark.parametrize("invert", [False, True])
def test_granular_entry_preserves_interference(
        monkeypatch, submode, invert):
    unit = 0.05 * _track(3)
    second = -unit if invert else unit.copy()
    output = _render_statistical_tracks(monkeypatch, unit, second, submode)
    np.testing.assert_allclose(output, unit + second, atol=1.e-12)


def test_nonoverlapping_statistical_tracks_keep_their_own_signs(monkeypatch):
    first = np.array([0.01, 0.0, 0.0, 0.0])
    second = np.array([0.0, 0.0, -0.02, 0.0])
    output = _render_statistical_tracks(
        monkeypatch, first, second, "mineral_pour")
    assert output[0] > 0.0
    assert output[2] < 0.0
    expected = sum(np.sum(track ** 2) for track in (first, second))
    assert np.sum(output.astype(float) ** 2) == pytest.approx(
        expected, rel=1.0e-6)


@pytest.mark.parametrize("submode", ["mineral_pour", "water_plunge"])
def test_actual_granular_entry_preserves_one_unit_track(monkeypatch, submode):
    unit = 0.05 * _track(3)
    output = _render_statistical_tracks(
        monkeypatch, unit, np.zeros_like(unit), submode)
    np.testing.assert_allclose(output, unit, rtol=1.0e-6, atol=2.0e-7)


def test_shared_event_surface_tracks_still_add_coherently(monkeypatch):
    unit = _track(1)
    from sensetwin.sensors.audio.pbr_engine.render.kernels import tracks
    monkeypatch.setattr(tracks, "grain_impacts", lambda *a, **kw: unit)
    obs = CausalSceneObservation("granular_flow", 0.1, len(unit), 0)
    event = DiscreteStrikeEvent(
        0.01, 0.001, event_role="grain", shared_event_id="shared")
    wall = resolve_si_material("ceramic")
    surfaces = {"grain": (wall, 1.0, 1.0, 1.0),
                "grain_pair": (None, 1.0, 1.0, 0.5)}
    from sensetwin.sensors.audio.pbr_engine.render.kernels.tracks import (
        _surface_impacts,
    )
    output = _surface_impacts(
        obs, {"grain": [event], "grain_pair": [event]}, surfaces,
        resolve_si_material("stone"), SR, 1.0)
    phase = tracks.component_phase(obs.seed, ("shared", "shared"))
    np.testing.assert_allclose(output, phase * (1 + np.sqrt(0.5)) * unit)


def test_same_time_surface_roles_keep_signed_pressure(monkeypatch):
    unit = _track(1)
    from sensetwin.sensors.audio.pbr_engine.render.kernels import tracks

    def impacted(events, *args, **kwargs):
        role = events[0].event_role
        return unit if role == "grain" else -unit

    monkeypatch.setattr(tracks, "grain_impacts", impacted)
    obs = CausalSceneObservation("granular_flow", 0.1, len(unit), 0)
    first = DiscreteStrikeEvent(0.01, 0.001, event_role="grain")
    second = DiscreteStrikeEvent(0.01, 0.001, event_role="grain_pair")
    wall = resolve_si_material("ceramic")
    surfaces = {"grain": (wall, 1.0, 1.0, 1.0),
                "grain_pair": (None, 1.0, 1.0, 0.5)}
    output = tracks._surface_impacts(
        obs, {"grain": [first], "grain_pair": [second]}, surfaces,
        resolve_si_material("stone"), SR, 1.0)
    a = tracks.component_phase(obs.seed, ("independent", ("grain", 0)))
    b = tracks.component_phase(obs.seed, ("independent", ("grain_pair", 0)))
    expected = np.sum(((a - b * np.sqrt(.5)) * unit)**2)
    assert np.sum(output**2) == pytest.approx(expected, rel=1.0e-12)


def test_bed_sources_add_signed_pressure(monkeypatch):
    unit = np.full(8, 0.05)
    obs = CausalSceneObservation(
        "granular_flow", 8/SR, 8, 0, granular_submode="scoop",
        power_w_48k=np.ones(8), aux_power_w_48k=np.ones(8),
    )
    props = {"tool_span_m": 0.2, "tool_gauge_m": 0.01}
    grain = resolve_si_material("stone")
    wall = resolve_si_material("ceramic")
    for second in (unit.copy(), -unit):
        values = iter((unit, second))
        monkeypatch.setattr(track_bed, "_bed_track", lambda *args: next(values))
        output = track_bed._bed_tracks(
            obs, props, grain, wall, wall, wall, SR, 1.0)
        np.testing.assert_array_equal(output, unit + second)


def test_water_cavity_bands_keep_their_excitation_phases(monkeypatch):
    unit = np.full(8, 0.05)
    obs = CausalSceneObservation(
        "granular_flow", 8/SR, 8, 0, secondary_material="water",
        viscosity_cst=1.0,
    )
    events = [
        DiscreteStrikeEvent(0.01, 0.001, v_impact_m_s=0.1),
        DiscreteStrikeEvent(0.01, 0.001, v_impact_m_s=1.0),
    ]
    monkeypatch.setattr(
        tracks, "_pulse_train",
        lambda rows, n, sr: np.full(n, rows[0].v_impact_m_s))
    monkeypatch.setattr(
        tracks, "liquid_entry",
        lambda drive, *args: unit*np.sign(drive[0]))
    output = tracks._water_slap_impacts(
        obs, {"water_slap": events}, resolve_si_material("stone"),
        0.001, SR, 1.0)
    water = resolve_si_material("water")
    _, cavities = tracks._cavity_bands(
        {"water_slap": events}, resolve_si_material("stone"), water, .001)
    keys = tracks._water_groups(cavities)
    phases = [tracks.component_phase(obs.seed, key) for key in keys]
    np.testing.assert_array_equal(output, sum(phases) * unit)


def test_shared_event_id_must_be_nonempty_when_present():
    with pytest.raises(ValueError, match="shared_event_id"):
        DiscreteStrikeEvent(0.0, 1.0, shared_event_id=" ")

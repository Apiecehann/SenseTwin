"""Body-bank geometry, modes, and support loading."""
from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    PBRPhysicalRenderer,
)
from sensetwin.sensors.audio.pbr_engine.si_materials import (
    resolve_si_material as material,
)
from physical_fixtures import (
    canary_observations,
    compile_obs,
    observation,
    renderer as renderer,
    _bowl_ring,
)


def test_support_boundary_sets_shell_ring(renderer):
    obs = canary_observations()["nest"]
    cup, bowl, table = renderer._contact_geometry(obs)
    assert cup.support_boundary == "nested_in_vessel"
    assert bowl.support_boundary == "table_resting"
    assert (table.shape, table.material) == ("flat_table", "hardwood")
    free = _bowl_ring(renderer, "free", table)
    clamped = _bowl_ring(renderer, "edge_clamped", table)
    assert min(free) < 300
    assert np.all(free < clamped)


def test_a_resting_bowl_stiffens_its_foot(renderer):
    obs = canary_observations()["nest"]
    _, _, table = renderer._contact_geometry(obs)
    free = _bowl_ring(renderer, "free", table)
    held = _bowl_ring(renderer, "table_resting", table)
    assert min(held) > 300
    assert np.all(free < held)
    assert np.all(held < _bowl_ring(renderer, "edge_clamped", table))
    assert np.all(
        _bowl_ring(renderer, "table_resting",
                   replace(table, material="open_cell_foam")) < held)


@pytest.mark.parametrize("key", ["woven_textile_mat", "open_cell_foam"],
                         ids=["woven-textile-mat", "open-cell-foam"])
def test_porous_floor_bank_is_compression_only(key):
    obs = observation("mat")
    _, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    bank = compile_body_resonator(material(key), replace(b, material=key))
    assert set(bank.labels) == {"compression"}
    a, width, depth = b.dims_m
    drainage = np.sqrt(depth * np.sqrt(a * width / np.pi))
    mat = material(key)
    speed = mat.wave_speed_m_s * np.sqrt(1 - mat.porosity_fibrous)
    odd = 2 * np.arange(len(bank.labels)) + 1
    np.testing.assert_allclose(bank.frequency_hz, speed * odd / (4 * drainage))
    assert len(odd) >= 3 and bank.frequency_hz[0] < 260
    assert max(bank.rt60_s) <= .018 and max(1 / bank.loss_eta) <= 2.5


def test_block_bank_modes_scale_with_geometry():
    a, b, table = PBRPhysicalRenderer._contact_geometry(observation("wood"))
    m = material(a.material)
    single = compile_body_resonator(m, a)
    larger = replace(
        a, dims_m=tuple(2*d for d in a.dims_m), mass_kg=8*a.mass_kg)
    double = compile_body_resonator(m, larger)
    np.testing.assert_allclose(double.frequency_hz, single.frequency_hz / 2)
    assert single.labels.count("axial") == 3
    assert single.labels.count("torsion") == 3
    assert single.labels.count("bend") >= 6
    loaded = compile_body_resonator(m, b, table)
    assert min(loaded.frequency_hz) < min(single.frequency_hz)
    assert "table" in loaded.labels


def test_modal_energy_stays_below_strike_energy():
    a, b, table = PBRPhysicalRenderer._contact_geometry(observation("wood"))
    m = material(a.material)
    single = compile_body_resonator(m, a)
    loaded = compile_body_resonator(m, b, table)
    for body, bank in ((a, single), (b, loaded)):
        energy = np.sum(bank.per_event_pickup_gains**2 / bank.mass_kg)
        assert energy <= 1 / (4 * body.mass_kg) * (1 + 1e-12)


def test_vessel_shell_mass_matches_its_volume():
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    _, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    r, h, wall = b.dims_m
    volume = math.pi * r * (2*h*wall + r*b.wall_thickness_m)
    mass = material("aluminum").density_kg_m3 * volume
    assert b.mass_kg == pytest.approx(mass)


def test_vessel_air_column_resonates_on_height():
    points = [(0.036, 0.0, 0.145), (0.0, 0.0, 0.0)]
    short = compile_obs(observation("cup", points, vessel_height_m=0.155))
    tall = compile_obs(observation("cup", points, vessel_height_m=0.25))
    short_air = short.body_b.labels.index("air_column")
    tall_air = tall.body_b.labels.index("air_column")
    assert short.body_b.frequency_hz[short_air] > (
        tall.body_b.frequency_hz[tall_air])


def test_vessel_pickups_separate_strike_zones():
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    _, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    r = b.dims_m[0]
    bank = compile_obs(obs).body_b
    rim, floor = bank.per_event_pickup_gains
    air = bank.labels.index("air_column")
    labels = np.asarray(bank.labels)
    quiet = np.isin(labels, ("floor", "air_column"))
    shell = labels == "shell"
    assert np.all(np.abs(rim[quiet]) <= 1.e-12)
    assert np.all(np.abs(rim[shell]) > 3 * np.abs(floor[shell]))
    floors = np.flatnonzero(np.asarray(bank.labels) == "floor")
    assert floors.size and abs(floor[air]) > 0.0
    assert np.all(np.abs(floor[floors]) > 0.0)
    off_axis = compile_obs(observation("cup", [(0.3 * r, 0.0, 0.0)])).body_b
    assert np.all(np.abs(off_axis.per_event_pickup_gains[0, floors]) > 0.0)


def test_vessel_render_reports_strike_zones(renderer):
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    y, meta = renderer.render_stream_window(obs)
    assert meta["strike_zones"] == ["rim", "inner_floor"]
    assert np.max(abs(y)) > .001
    assert np.max(abs(y[int(.02*SR):int(.10*SR)])) > 1e-4


def test_a_deeper_box_lowers_its_panels(renderer):
    """The box's lowest mode is a panel, so a deeper box lowers it.

    A deeper cavity makes the side panels longer, and the trapped air is
    softer, so every panel family moves down together.
    """
    center = observation("box")
    _, box, _ = renderer._contact_geometry(center)
    a, b, h_air = box.dims_m
    mat = material(box.material)
    bank = compile_obs(center).body_b
    deeper = compile_body_resonator(
        mat, replace(box, dims_m=(a, b, 1.5*h_air)))
    assert deeper.frequency_hz[0] < bank.frequency_hz[0]
    assert bank.frequency_hz[0] > 0.0
    for modes in (bank, deeper):
        assert modes.labels.count("plate_11") == 6
        assert all(label.startswith("plate_") for label in modes.labels)
        assert all(label[6:].isdigit() for label in modes.labels)


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_backed_mat_bank_stays_compression_only(thickness):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    assert set(bank.labels) == {"compression"}
    from scipy.special import jn_zeros

    assert len(bank.labels) >= 3
    assert 115 <= bank.frequency_hz[0] <= 220
    # The axisymmetric pressure field has zero radial slope at its rim.
    roots = jn_zeros(1, len(bank.labels) - 1)
    shifts = bank.frequency_hz[1:]**2 - bank.frequency_hz[0]**2
    np.testing.assert_allclose(shifts / shifts[0], (roots / roots[0])**2)
    assert np.all(bank.rt60_s <= .018)
    assert np.all(1/bank.loss_eta <= 2.2)
    assert np.all(np.pi*bank.frequency_hz*bank.rt60_s/np.log(1000) <= 2.2)


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_table_extension_adds_no_mass(thickness):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    # Extending the tabletop outside the local drainage patch adds no moving
    # mass; the aperture grows, so the radiated gain is allowed to change.
    wider = compile_obs(
        replace(obs, support_dims_m=(1., .8, thickness))).body_b
    np.testing.assert_allclose(wider.frequency_hz, bank.frequency_hz)
    np.testing.assert_allclose(wider.mass_kg, bank.mass_kg)
    np.testing.assert_allclose(wider.gain_rad, bank.gain_rad)


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_ball_mass_lowers_mat_modes(thickness, renderer):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    ball, mat, _ = renderer._contact_geometry(obs)
    heavier = compile_body_resonator(material(mat.material), mat,
        contact_load=(replace(ball, mass_kg=2*ball.mass_kg),
                      material(ball.material)))
    assert np.all(heavier.frequency_hz < bank.frequency_hz)

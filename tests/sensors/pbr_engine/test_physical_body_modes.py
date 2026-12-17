"""Body-bank geometry, modes, and support loading."""
from dataclasses import replace
import math
import numpy as np
import pytest
from sensetwin.sensors.audio.pbr_engine.physics.body import compile_body_resonator
from sensetwin.sensors.audio.pbr_engine.extraction.regex import SR
from sensetwin.sensors.audio.pbr_engine.render.renderer import PBRPhysicalRenderer
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material as material
from physical_fixtures import (
    MECHANISMS,
    ROOT,
    canary_observations,
    compile_obs,
    observation,
    renderer,
    _bowl_ring,
)


def test_support_boundary_sets_shell_ring(renderer):
    obs = canary_observations()["nest"]
    cup, bowl, table = renderer._contact_geometry(obs)
    assert cup.support_boundary == "nested_in_vessel" and bowl.support_boundary == "table_resting"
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
    assert 3 <= len(bank.labels) <= 4 and set(bank.labels) == {"compression"}
    assert max(bank.frequency_hz) < 260 and max(bank.rt60_s) <= .018 and max(1/bank.loss_eta) <= 2.5


def test_block_bank_modes_scale_with_geometry():
    a, b, table = PBRPhysicalRenderer._contact_geometry(observation("wood"))
    m = material(a.material)
    single = compile_body_resonator(m, a)
    double = compile_body_resonator(m, replace(a, dims_m=tuple(2*d for d in a.dims_m), mass_kg=8*a.mass_kg))
    assert double.frequency_hz[0] == pytest.approx(single.frequency_hz[0]/2)
    assert 14 <= single.labels.count("weyl") <= 20
    loaded = compile_body_resonator(m, b, table)
    assert min(loaded.frequency_hz) < min(single.frequency_hz) and "table" in loaded.labels


def test_modal_energy_stays_below_strike_energy():
    a, b, table = PBRPhysicalRenderer._contact_geometry(observation("wood"))
    m = material(a.material)
    single = compile_body_resonator(m, a)
    loaded = compile_body_resonator(m, b, table)
    for body, bank in ((a, single), (b, loaded)):
        assert np.sum(bank.per_event_pickup_gains**2/bank.mass_kg) <= 1/(4*body.mass_kg)*(1+1e-12)


def test_vessel_shell_mass_matches_its_volume():
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    _, b, _ = PBRPhysicalRenderer._contact_geometry(obs)
    r, h, wall = b.dims_m
    assert b.mass_kg == pytest.approx(material("aluminum").density_kg_m3*math.pi*r*(2*h*wall+r*b.wall_thickness_m))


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
    for i, label in enumerate(bank.labels):
        if label in {"floor", "air_column"}:
            assert abs(rim[i]) <= 1.0e-12
        elif label == "shell":
            assert abs(rim[i]) > 3 * abs(floor[i])
    floors = np.flatnonzero(np.asarray(bank.labels) == "floor")
    assert floors.size and abs(floor[air]) > 0.0
    assert np.all(np.abs(floor[floors]) > 0.0)
    off_axis = compile_obs(observation("cup", [(0.3 * r, 0.0, 0.0)])).body_b
    assert np.all(np.abs(off_axis.per_event_pickup_gains[0, floors]) > 0.0)


def test_vessel_render_reports_strike_zones(renderer):
    obs = observation("cup", [(.036, 0., .145), (0., 0., 0.)])
    y, meta = renderer.render_stream_window(obs)
    assert meta["strike_zones"] == ["rim", "inner_floor"] and np.max(abs(y)) > .001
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
    deeper = compile_body_resonator(mat, replace(box, dims_m=(a, b, 1.5*h_air)))
    assert deeper.frequency_hz[0] < bank.frequency_hz[0]
    assert bank.frequency_hz[0] > 0.0
    assert set(bank.labels) <= {"plate_11", "plate_12", "plate_13",
                                "plate_14", "plate_21", "plate_22",
                                "plate_23", "plate_31"}


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_backed_mat_bank_stays_compression_only(thickness):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    assert set(bank.labels) == {"compression"}
    assert len(bank.labels) in (3, 4)
    assert 115 <= min(bank.frequency_hz) <= max(bank.frequency_hz) <= 220
    assert np.all(bank.rt60_s <= .018)
    assert np.all(1/bank.loss_eta <= 2.2)
    assert np.all(np.pi*bank.frequency_hz*bank.rt60_s/np.log(1000) <= 2.2)


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_table_extension_adds_no_mass(thickness):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    # Extending the tabletop outside the local drainage patch adds no moving
    # mass; the aperture grows, so the radiated gain is allowed to change.
    wider = compile_obs(replace(obs, support_dims_m=(1., .8, thickness))).body_b
    np.testing.assert_allclose(wider.frequency_hz, bank.frequency_hz)
    np.testing.assert_allclose(wider.mass_kg, bank.mass_kg)
    np.testing.assert_allclose(wider.gain_rad, bank.gain_rad)


@pytest.mark.parametrize("thickness", [.010, .0125, .015])
def test_ball_mass_lowers_mat_modes(thickness, renderer):
    obs = observation("mat", support_dims_m=(.35, .28, thickness))
    bank = compile_obs(obs).body_b
    ball, mat, _ = renderer._contact_geometry(obs)
    heavier = compile_body_resonator(material(mat.material), mat,
        contact_load=(replace(ball, mass_kg=2*ball.mass_kg), material(ball.material)))
    assert np.all(heavier.frequency_hz < bank.frequency_hz)

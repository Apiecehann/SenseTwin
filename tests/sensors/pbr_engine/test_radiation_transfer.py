"""Reciprocal strike impulse, material loss and independent radiation."""
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from receiver_reference import observe

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.physics.body import (
    compile_body_resonator,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    assembly_radiation, compile_assembly, porous_pad_scene, wall_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.rail import (
    _wall_resonator,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.modal import (
    render_modal_impacts,
)


def _bank(pickup):
    return ModalBank(
        np.array([500., 600.]), np.full(2, .2), np.array([1., .25]),
        np.array([2., 0.]), np.array([[1., pickup]]), ("a", "b"),
        np.full(2, .01))


def _strike(bank, measured=None, direct=True):
    wood = resolve_si_material("hardwood")
    event = SimpleNamespace(
        time_s=0., energy_j=.005, v_impact_m_s=.1, tau_c_s=.001,
        measured_load=measured)
    return render_modal_impacts(
        bank, [event], 480, 1., wood, wood, include_direct=direct)


@pytest.mark.parametrize("direct", [False, True])
def test_silent_mode_participates_in_point_recoil(direct):
    # Unit incident mass plus a unit modal mass give inverse mass 2/kg.
    # A silent quarter-kilogram mode takes it to 6/kg at unit pickup.
    baseline = _strike(_bank(0.), direct=direct)
    coupled = _strike(_bank(1.), direct=direct)
    assert np.max(abs(baseline)) > 0.
    np.testing.assert_allclose(coupled, baseline / 3, rtol=1e-12, atol=1e-15)


def test_measured_impulse_bypasses_inertia_solve():
    impulse = .01
    load = (impulse, .001, 10.)
    expected = _strike(_bank(0.), load, direct=False)
    width = round(.001 * SR)
    time = np.arange(len(expected)) / SR
    gamma = np.log(1000.) / .2
    free = np.exp((-gamma + 2j * np.pi * 500.) * time)
    state = np.convolve(free, np.full(width, impulse / width))
    analytic = observe(state[:len(time)], 500., gamma, SR, 2., 0.)
    assert expected[0] == 0.
    np.testing.assert_allclose(expected, analytic, rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(
        _strike(_bank(1.), load, direct=False), expected)


def test_receiver_gain_does_not_control_the_impulse():
    bank = _bank(1.)
    loud = replace(bank, radiation_gain=bank.radiation_gain * 1e5)
    output = _strike(loud, direct=False)
    assert np.max(abs(output)) > 1.
    np.testing.assert_allclose(
        output, 1e5 * _strike(bank, direct=False), atol=1e-11)


@pytest.mark.parametrize("depth", [.001, .0001])
def test_thin_pad_keeps_each_piston_resistance(depth):
    dims = (.2, .2, depth)
    spec = porous_pad_scene(dims_m=dims)
    bank = compile_assembly(spec).bank
    mat = resolve_si_material("open_cell_foam")
    area = dims[0] * dims[1]
    # Depth sine modes carry half the slab mass. Integrate a unit
    # distributed load against each normalized quarter wave.
    odd = 2 * np.arange(len(bank.frequency_hz)) + 1
    masses = mat.density_kg_m3 * area * depth / 2
    weights = 8 / (np.pi * odd)**2
    speed = mat.wave_speed_m_s * np.sqrt(1 - mat.porosity_fibrous)
    path = np.sqrt(depth * np.sqrt(area / np.pi))
    np.testing.assert_allclose(bank.frequency_hz, speed * odd / (4 * path))
    omega = 2 * np.pi * bank.frequency_hz
    ka = omega * math.sqrt(area / np.pi) / C_AIR
    resistance = AIR_IMPEDANCE * area * weights / masses / (1 + ka**-2)
    total = 2 * np.log(1000.) / bank.rt60_s
    assert np.all(total > resistance)
    assert (sum(resistance / total) > 1.) == (depth == .0001)
    np.testing.assert_allclose(bank.radiation_resistance, resistance)
    np.testing.assert_allclose(
        4 * np.pi * abs(bank.radiation_gain)**2 / AIR_IMPEDANCE, resistance)


def test_negative_resistance_is_a_model_error():
    pad = build_component(porous_pad_scene().elements[0])
    invalid = replace(pad, radiation_resistance=-pad.radiation_resistance)
    with pytest.raises(ValueError, match="resistance"):
        assembly_radiation.radiation_metrics(
            [invalid], {pad.element_id: 0}, pad.M, np.ones(4))


def test_legacy_wall_radiates_the_same_field_as_graph():
    mat = resolve_si_material("steel")
    dims = (.60, .40, .02)
    mass = mat.density_kg_m3 * math.prod(dims)
    geom = BodyGeometrySpec(
        mat.name, "fixed_wall", mass, dims, dims[2], "fixed_static")
    wall = _wall_resonator(mat, geom, np.zeros((1, 3)), None, 1.)
    graph = compile_assembly(wall_scene(material=mat.name)).bank
    np.testing.assert_allclose(wall.radiation_gain, graph.radiation_gain)
    np.testing.assert_allclose(wall.rt60_s, graph.rt60_s)
    np.testing.assert_allclose(
        wall.radiation_resistance, graph.radiation_resistance)
    total = 2 * np.log(1000.) / wall.rt60_s
    assert sum(wall.radiation_resistance / total) > 1.
    assert np.all(wall.radiation_resistance < total)
    with pytest.raises(ValueError, match="damping scale"):
        _wall_resonator(mat, geom, np.zeros((1, 3)), None, -.01)


def test_thin_plate_distinguishes_radiation_from_receiver_nulls():
    wood = resolve_si_material("hardwood")
    dims = (.23, .18, .0001)
    mass = wood.density_kg_m3 * math.prod(dims)
    plate = BodyGeometrySpec(wood.name, "flat_plate", mass, dims, dims[2])
    bank = compile_body_resonator(wood, plate)
    total = 2 * np.log(1000.) * bank.mass_kg / bank.rt60_s
    assert np.all(bank.radiation_resistance < total)
    nulls = np.abs(bank.radiation_gain) < 1e-14
    assert np.any(nulls)
    assert np.all(bank.radiation_resistance[nulls] > 0.)

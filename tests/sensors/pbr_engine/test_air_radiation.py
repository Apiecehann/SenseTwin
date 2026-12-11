"""The pipe mouth and the neck's mouths radiate through the engine aperture."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    C_AIR,
    PI,
    RHO_AIR,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    compile_assembly,
    guitar_body,
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.inertia import (
    volume_inertia,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    ElementSpec,
    PortSpec,
)

_NECK = (0.03, 0.02, 0.02)


def _air_column(length=0.12, diameter=0.16):
    return ElementSpec(
        "air", "air_column", "air", (length, diameter, 0.0),
        ports=(PortSpec("volume", "volume"),),
    )


def _duct(mouths=(-1.0, 1.0), dims=_NECK):
    return ElementSpec(
        "neck", "duct", "air", dims,
        ports=(PortSpec("volume", "volume"),), duct_mouths=mouths,
    )


def test_the_mouth_is_a_piston_at_the_pipe_frequency():
    component = build_component(_air_column())
    frequency = float(np.sqrt(component.K[0, 0])) / (2.0 * PI)
    radius = 0.08
    expected = 0.5 * RHO_AIR * frequency * PI * radius ** 2
    assert component.aperture is not None
    gain = component.aperture.gain_modal()[0]
    assert gain.real == pytest.approx(expected, rel=2.0e-2)
    assert abs(gain.imag) < 0.05 * expected


def test_the_quarter_wave_frequency_keeps_the_open_end_correction():
    component = build_component(_air_column())
    expected = C_AIR / (4.0 * (0.12 + 0.61 * 0.08))
    assert (math.sqrt(component.K[0, 0]) / (2.0 * PI)
            == pytest.approx(expected, rel=1.0e-12))


def test_duct_inertia_keeps_volume_units_and_numerical_response():
    component = build_component(_duct())
    length, width, height = _NECK
    area = width * height
    expected = RHO_AIR * (length + 1.7 * np.sqrt(area / PI)) / area
    record = component.modal_inertia[0]
    assert record == volume_inertia(expected)
    assert record.coordinate == "volume_displacement"
    assert record.unit == "kg/m^4"
    assert component.M[0, 0] == pytest.approx(expected, rel=1.0e-14)
    assert component.port_maps["volume"][0, 0] == 1.0
    assert np.sqrt(component.K[0, 0]) / (2.0 * PI) == 0.0
    assert component.aperture.gain_at(300.0)[0] == pytest.approx(
        5.405728298230702 + 29.744616855135316j, rel=1.0e-12)
    assert component.aperture.gain_modal()[0] == pytest.approx(
        1.805745999021989 + 3.3082866114539717j, rel=1.0e-12)


def test_a_free_plug_is_a_dipole():
    frequency = 300.0
    length = _NECK[0]
    k = 2.0 * PI * frequency / C_AIR
    gain = build_component(_duct()).aperture.gain_at(frequency)[0]
    expected = 0.5 * RHO_AIR * frequency * (
        np.exp(1j * k * length / 2.0) / (1.0 - length / 2.0)
        - np.exp(-1j * k * length / 2.0) / (1.0 + length / 2.0)
    )
    # A point-mouth limit: the quadrated face differs by a fraction of a
    # percent at one metre.
    assert gain == pytest.approx(expected, rel=5.0e-3, abs=1.0e-12)
    # The two mouths cancel: a dipole is far weaker than one open mouth and
    # leads it by about a quarter cycle.
    single = build_component(_duct(mouths=(0.0, 1.0)))
    loud = single.aperture.gain_at(frequency)[0]
    assert abs(gain) < 0.2 * abs(loud)
    assert gain.imag > 4.0 * abs(gain.real)


def test_a_port_fed_neck_radiates_from_one_mouth():
    frequency = 300.0
    length = _NECK[0]
    neck = build_component(_duct(mouths=(0.0, 1.0)))
    gain = neck.aperture.gain_at(frequency)[0]
    k = 2.0 * PI * frequency / C_AIR
    expected = (0.5 * RHO_AIR * frequency * np.exp(1j * k * length / 2.0)
                / (1.0 - length / 2.0))
    assert gain == pytest.approx(expected, rel=5.0e-3)
    dipole = build_component(_duct()).aperture.gain_at(frequency)[0]
    k = 2.0 * PI * frequency / C_AIR
    assert abs(gain) / abs(dipole) == pytest.approx(
        1.0 / (k * length), rel=0.1
    )



def test_the_vessel_air_mode_radiates_from_the_mouth():
    bank = compile_assembly(vessel_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    air = labels.index("air_column")
    frequency = float(bank.frequency_hz[air])
    expected = 0.5 * RHO_AIR * frequency * PI * 0.08 ** 2
    assert abs(bank.radiation_gain[air]) > 0.5 * expected
    gamma = math.log(1000.0) / float(bank.rt60_s[air])
    radiated = 4.0 * PI * abs(bank.radiation_gain[air]) ** 2 / AIR_IMPEDANCE
    assert radiated <= 2.0 * bank.mass_kg[air] * gamma


def _guitar(mouths):
    spec = guitar_body()
    elements = tuple(
        replace(element, duct_mouths=mouths) if element.kind == "duct"
        else element
        for element in spec.elements
    )
    return compile_assembly(replace(spec, elements=elements)).bank


def test_the_soundhole_radiates_from_its_open_mouth():
    open_bank = _guitar((0.0, 1.0))
    free_bank = _guitar((-1.0, 1.0))
    assert np.all(np.isfinite(open_bank.radiation_gain))
    assert abs(open_bank.radiation_gain[0]) > 0.0
    # A free plug's dipole is kL weaker, so capping the cavity side would
    # lengthen the Helmholtz decay.
    assert float(open_bank.rt60_s[0]) < float(free_bank.rt60_s[0])


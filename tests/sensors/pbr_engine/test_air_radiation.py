"""The open pipe mouth radiates through the engine's aperture."""
from __future__ import annotations

import math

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
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    ElementSpec,
    PortSpec,
)


def _air_column(length=0.12, diameter=0.16, modes=1):
    return ElementSpec(
        "air", "air_column", "air", (length, diameter, 0.0),
        ports=(PortSpec("volume", "volume"),), max_modes=modes,
    )


def test_the_mouth_is_a_piston_at_the_pipe_frequency():
    component = build_component(_air_column())
    frequency = float(np.sqrt(component.K[0, 0])) / (2.0 * PI)
    radius = 0.08
    area = PI * radius ** 2
    expected = RHO_AIR * frequency * area
    assert component.aperture is not None
    gain = component.aperture.gain_modal()[0]
    assert gain.real == pytest.approx(expected, rel=2.0e-2)
    assert abs(gain.imag) < 0.05 * expected


def test_the_quarter_wave_frequency_keeps_the_open_end_correction():
    component = build_component(_air_column())
    expected = C_AIR / (4.0 * (0.12 + 0.61 * 0.08))
    assert (math.sqrt(component.K[0, 0]) / (2.0 * PI)
            == pytest.approx(expected, rel=1.0e-12))


def test_the_sealed_cavity_and_the_duct_stay_unprojected():
    cavity = ElementSpec(
        "air", "air_volume", "air", (0.10, 0.10, 0.12),
        ports=(PortSpec("volume", "volume"),), max_modes=2,
    )
    duct = ElementSpec(
        "neck", "duct", "air", (0.03, 0.02, 0.02),
        ports=(PortSpec("volume", "volume"),),
    )
    assert build_component(cavity).aperture is None
    assert build_component(duct).aperture is None


def test_the_vessel_air_mode_radiates_from_the_mouth():
    bank = compile_assembly(vessel_scene()).bank
    labels = [label.split(":", 1)[1] for label in bank.labels]
    air = labels.index("air_column")
    frequency = float(bank.frequency_hz[air])
    expected = RHO_AIR * frequency * PI * 0.08 ** 2
    assert abs(bank.radiation_gain[air]) > 0.5 * expected
    gamma = math.log(1000.0) / float(bank.rt60_s[air])
    radiated = 4.0 * PI * abs(bank.radiation_gain[air]) ** 2 / AIR_IMPEDANCE
    assert radiated <= 2.0 * bank.mass_kg[air] * gamma

"""Open air column element."""
from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)


def _air_column() -> ElementSpec:
    return ElementSpec(
        "air", "air_column", "air", (0.12, 0.16, 0.16),
        ports=(PortSpec("volume", "volume"),), max_modes=1,
    )


def test_air_column_frequency_includes_the_end_correction():
    component = build_component(_air_column())
    expected = C_AIR / (4.0 * (0.12 + 0.61 * 0.08))
    assert math.sqrt(component.K[0, 0]) / (2.0 * math.pi) == pytest.approx(
        expected, rel=1.0e-12
    )
    assert component.labels == ("air_column",)


def test_air_column_has_one_volume_channel():
    component = build_component(_air_column())
    assert component.port_maps["volume"].shape == (1, 1)
    assert component.port_maps["volume"][0, 0] == pytest.approx(
        1.0, rel=1.0e-12
    )
    assert component.radiation_resistance[0] >= 0.0


def test_air_column_rejects_a_point_port():
    element = ElementSpec(
        "air", "air_column", "air", (0.12, 0.16, 0.16),
        ports=(PortSpec("point", "point"),),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())

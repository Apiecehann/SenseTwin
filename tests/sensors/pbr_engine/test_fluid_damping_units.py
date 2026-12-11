"""Fluid damping units follow length and volume coordinates explicitly."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, AssemblySpecError, ElementSpec, JunctionSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.junctions import (
    build_junctions,
)


def _volume_spec(*, area_m2=None, **junction_fields):
    elements = tuple(
        ElementSpec(
            name, "duct", "air", (0.10, 0.02, 0.02),
            ports=(PortSpec("port", "volume", area_m2=area_m2),),
        )
        for name in ("a", "b")
    )
    junction = JunctionSpec(
        "cavity", "fluid", ("a.port", "b.port"),
        volume_m3=0.001, signs=(1.0, -1.0), **junction_fields,
    )
    return AssemblySpec(elements, (junction,))


def _area_spec(**junction_fields):
    elements = tuple(
        ElementSpec(
            name, "plate", "hardwood", (0.10, 0.10, 0.004),
            boundary="free", thickness_m=0.004,
            ports=(PortSpec("area", "area"),),
        )
        for name in ("a", "b")
    )
    junction = JunctionSpec(
        "cavity", "fluid", ("a.area", "b.area"),
        volume_m3=0.001, signs=(1.0, -1.0), **junction_fields,
    )
    return AssemblySpec(elements, (junction,))


def test_volume_coordinate_rejects_length_damping():
    with pytest.raises(AssemblySpecError, match="volume ports"):
        _volume_spec(damping_ns_m=1.0)


def test_volume_damping_field_requires_a_volume_port():
    with pytest.raises(AssemblySpecError, match="volume port"):
        _area_spec(fluid_damping_pa_s_m3=1.0)


def test_length_coordinate_keeps_its_original_damping_field():
    spec = _area_spec(damping_ns_m=2.0)
    assert spec.junctions[0].damping_ns_m == 2.0


def test_volume_damping_enters_the_coordinate_matrix_once():
    spec = _volume_spec(fluid_damping_pa_s_m3=3.0)
    components = [build_component(element) for element in spec.elements]
    block = build_junctions(spec, components, {"a": 0, "b": 1})
    expected = np.array([[3.0, -3.0], [-3.0, 3.0]])
    np.testing.assert_allclose(block.D, expected)


def test_volume_weight_cannot_be_replaced_by_an_area():
    spec = _volume_spec(area_m2=0.0004, fluid_damping_pa_s_m3=3.0)
    components = [build_component(element) for element in spec.elements]
    block = build_junctions(spec, components, {"a": 0, "b": 1})
    expected = np.array([[3.0, -3.0], [-3.0, 3.0]])
    np.testing.assert_allclose(block.D, expected)

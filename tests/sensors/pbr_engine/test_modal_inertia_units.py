"""Generalized inertia records keep coordinate units explicit."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from sensetwin.sensors.audio.pbr_engine.physics.body.graph_source import (
    _mass_of,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    ModalInertia,
    mass_inertia,
    volume_inertia,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_duct import (
    build_duct,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    ElementSpec,
    PortSpec,
)


def test_length_and_volume_coordinates_state_distinct_si_units():
    assert mass_inertia(2.0) == ModalInertia(2.0, "length", "kg")
    assert volume_inertia(90.3) == ModalInertia(
        90.3, "volume_displacement", "kg/m^4",
    )


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_inertia_rejects_nonpositive_or_nonfinite_values(value):
    with pytest.raises(ValueError, match="positive and finite"):
        mass_inertia(value)


def test_inertia_rejects_a_misleading_unit():
    with pytest.raises(ValueError, match="coordinate and SI unit"):
        ModalInertia(90.3, "volume_displacement", "kg")


def _duct():
    return build_duct(ElementSpec(
        "neck", "duct", "air", (0.03, 0.02, 0.02),
        ports=(PortSpec("volume", "volume"),),
    ))


def _corrupt_record(value=1.0, coordinate="length", unit="kg"):
    record = object.__new__(ModalInertia)
    object.__setattr__(record, "value", value)
    object.__setattr__(record, "coordinate", coordinate)
    object.__setattr__(record, "unit", unit)
    return record


def test_component_requires_modal_inertia_records():
    with pytest.raises(ValueError, match="must be ModalInertia"):
        replace(_duct(), modal_inertia=(1.0,))


def test_component_requires_a_tuple_of_records():
    with pytest.raises(ValueError, match="must be a tuple"):
        replace(_duct(), modal_inertia=[volume_inertia(1.0)])


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_component_revalidates_each_record_value(value):
    with pytest.raises(ValueError, match="positive and finite"):
        replace(_duct(), modal_inertia=(_corrupt_record(value),))


@pytest.mark.parametrize("coordinate,unit", [
    ("length", "kg/m^4"),
    ("volume_displacement", "kg"),
    ("unknown", "kg"),
])
def test_component_revalidates_each_record_coordinate(coordinate, unit):
    with pytest.raises(ValueError, match="coordinate and SI unit"):
        replace(_duct(), modal_inertia=(
            _corrupt_record(coordinate=coordinate, unit=unit),
        ))


def test_body_mass_reader_accepts_only_length_per_kg():
    compiled = SimpleNamespace(mode_inertia=(mass_inertia(2.0),))
    assert _mass_of(compiled, 0, "mode") == 2.0
    compiled = SimpleNamespace(mode_inertia=(volume_inertia(90.3),))
    with pytest.raises(ValueError, match="length/kg"):
        _mass_of(compiled, 0, "mode")


def test_assembly_preserves_the_dominant_inertia_record():
    from sensetwin.sensors.audio.pbr_engine.physics.graph.assemble import (
        _mode_inertia,
    )

    component = _duct()
    records = _mode_inertia(((component, 0),))
    assert records[0] is component.modal_inertia[0]

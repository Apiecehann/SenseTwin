"""Beam element: bending and axial modes of a one-dimensional member."""
from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import PI
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.plate import (
    _plate_scale,
)


def _beam(boundary: str = "clamped", basis: str = "bending",
          max_modes: int = 1, port_x: float = 0.30) -> ElementSpec:
    return ElementSpec(
        "beam", "beam", "hardwood", (0.30, 0.02, 0.004),
        boundary=boundary, beam_basis=basis, max_modes=max_modes,
        ports=(PortSpec("tip", "point", position=(port_x, 0.0, 0.0)),),
    )


def test_bending_frequency_uses_the_plate_scale():
    mat = resolve_si_material("hardwood")
    component = build_component(_beam())
    expected = (_plate_scale(mat, 0.004)
                * (4.730040744862704 / 0.30) ** 2 / (2.0 * PI))
    assert math.sqrt(component.K[0, 0]) / (2.0 * PI) == pytest.approx(
        expected, rel=1.0e-12
    )
    assert component.labels == ("beam_bend",)


def test_beam_mass_and_port_are_physical():
    mat = resolve_si_material("hardwood")
    component = build_component(_beam(port_x=0.15))
    mass = mat.density_kg_m3 * 0.30 * 0.02 * 0.004
    assert component.total_mass_kg == pytest.approx(mass, rel=1.0e-12)
    assert component.port_maps["tip"].shape == (1, 1)
    assert component.port_maps["tip"][0, 0] > 0.0
    assert component.radiation_resistance[0] >= 0.0


@pytest.mark.parametrize("boundary,factor", [
    ("clamped", 4.0),
    ("free", 2.0),
    ("simply_supported", 2.0),
])
def test_axial_frequency_follows_the_boundary(boundary, factor):
    mat = resolve_si_material("hardwood")
    component = build_component(_beam(boundary=boundary, basis="axial"))
    expected = mat.wave_speed_m_s / (factor * 0.30)
    assert math.sqrt(component.K[0, 0]) / (2.0 * PI) == pytest.approx(
        expected, rel=1.0e-12
    )
    assert component.labels == ("beam_axial",)


def test_a_beam_rejects_a_rigid_boundary():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_beam(boundary="rigid"),), ())


def test_an_unknown_beam_basis_is_rejected():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_beam(basis="torsion"),), ())


def test_a_beam_basis_is_rejected_on_another_element_kind():
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        thickness_m=0.004, beam_basis="axial",
        ports=(PortSpec("center", "point"),),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_clamped_bending_carries_the_frame_loss():
    component = build_component(_beam(boundary="clamped"))
    free = build_component(_beam(boundary="free"))
    assert component.damping_eta[0] > free.damping_eta[0]

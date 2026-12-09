"""Layer element and its scene calibration profile."""
from __future__ import annotations

import math

import pytest

from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    LayerProfile,
    PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.modal.shell import (
    _shear_patch,
)


def _profile(**overrides) -> LayerProfile:
    values = {
        "load_radius_m": 0.02,
        "boundary_eta": 0.1,
        "local_mass_kg": 0.05,
        "port_factor": 0.5,
        "corner_rolloff": True,
    }
    values.update(overrides)
    return LayerProfile(**values)


def _layer(profile: LayerProfile | None = None) -> ElementSpec:
    return ElementSpec(
        "pad", "layer", "silicone", (0.10, 0.10, 0.005),
        boundary="rigid", thickness_m=0.005, max_modes=1,
        ports=(PortSpec("p0", "point"),),
        profile=profile or _profile(), layer_basis="shear",
    )


def test_layer_shear_frequency_matches_the_patch_formula():
    mat = resolve_si_material("silicone")
    component = build_component(_layer())
    patch = _shear_patch(
        type("G", (), {"dims_m": (0.10, 0.10, 0.005),
                       "area_m2": 0.01})(),
        type("L", (), {"radius_m": 0.02})(),
    )
    _, span, _ = patch
    shear = math.sqrt(
        mat.contact_modulus_pa
        / (2.0 * (1.0 + mat.poisson) * mat.density_kg_m3)
    )
    expected = shear / (2.0 * span)
    assert math.sqrt(component.K[0, 0]) / (2.0 * math.pi) == pytest.approx(
        expected, rel=1.0e-12
    )
    assert component.labels == ("pad_shear",)


def test_layer_port_and_radiation_are_finite():
    component = build_component(_layer())
    assert component.port_maps["p0"].shape == (1, 1)
    assert component.port_maps["p0"][0, 0] > 0.0
    assert component.radiation_resistance[0] > 0.0


def test_a_layer_needs_a_profile():
    element = _layer()
    element = ElementSpec(
        element.id, element.kind, element.material, element.dims_m,
        boundary=element.boundary, thickness_m=element.thickness_m,
        ports=element.ports,
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_plate_profile_is_rejected_on_a_layer():
    from sensetwin.sensors.audio.pbr_engine.physics.graph import (
        PlateProfile,
    )

    element = _layer(profile=None)
    element = ElementSpec(
        element.id, element.kind, element.material, element.dims_m,
        boundary=element.boundary, thickness_m=element.thickness_m,
        ports=element.ports, profile=PlateProfile(),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_layer_profile_is_rejected_on_a_plate():
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.10, 0.10, 0.005),
        thickness_m=0.005, ports=(PortSpec("p0", "point"),),
        profile=_profile(),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_a_layer_basis_is_rejected_on_another_element():
    element = ElementSpec(
        "plate", "plate", "hardwood", (0.10, 0.10, 0.005),
        thickness_m=0.005, ports=(PortSpec("p0", "point"),),
        layer_basis="compression",
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_layer_profile_rejects_negative_loss():
    with pytest.raises(ValueError):
        LayerProfile(load_radius_m=0.02, boundary_eta=-1.0)

"""Which graph elements carry a coherent aperture today."""
from __future__ import annotations

from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.spec import (
    ElementSpec,
    PortSpec,
)


def _element(kind, dims, material="hardwood", **kwargs):
    return ElementSpec(
        "body", kind, material, dims,
        ports=(PortSpec("p", "point"),),
        **kwargs,
    )


def test_plate_and_circular_plate_are_coherent():
    plate = build_component(_element(
        "plate", (0.30, 0.20, 0.004),
        boundary="simply_supported", thickness_m=0.004, max_modes=3,
    ))
    circular = build_component(_element(
        "plate", (0.08, 0.08, 0.004), planform="circular",
        boundary="simply_supported", thickness_m=0.004, max_modes=2,
    ))
    assert plate.aperture is not None
    assert circular.aperture is not None


def test_wall_beam_rod_and_solid_are_coherent():
    wall = build_component(_element(
        "wall", (0.40, 0.30, 0.02), boundary="clamped",
        thickness_m=0.02, max_modes=3,
    ))
    beam = build_component(_element(
        "beam", (0.40, 0.03, 0.02), boundary="free",
        beam_basis="bending", max_modes=3,
    ))
    rod = build_component(_element(
        "rod", (0.40, 0.004, 0.004), boundary="free", max_modes=5,
    ))
    solid = build_component(_element(
        "solid", (0.08, 0.06, 0.04), boundary="free",
        solid_basis="block", max_modes=3,
    ))
    assert all(item.aperture is not None for item in (wall, beam, rod, solid))


def test_shell_and_cap_are_coherent():
    shell = build_component(_element(
        "shell", (0.08, 0.12, 0.003), boundary="free",
        thickness_m=0.003,
    ))
    cap = build_component(_element(
        "cap", (0.08, 0.04, 0.004), boundary="free",
        thickness_m=0.004,
    ))
    assert shell.aperture is not None
    assert cap.aperture is not None


def test_porous_is_a_documented_fallback():
    porous = build_component(_element(
        "porous", (0.20, 0.20, 0.012), material="open_cell_foam",
        boundary="table_resting", max_modes=2,
    ))
    assert porous.aperture is None


def test_the_open_pipe_mouth_is_coherent():
    column = build_component(ElementSpec(
        "air", "air_column", "air", (0.12, 0.16, 0.0),
        ports=(PortSpec("volume", "volume"),),
    ))
    assert column.aperture is not None


def test_the_sealed_cavity_has_no_radiating_surface():
    cavity = build_component(ElementSpec(
        "air", "air_volume", "air", (0.10, 0.10, 0.12),
        ports=(PortSpec("volume", "volume"),), max_modes=2,
    ))
    assert cavity.aperture is None


def test_the_plug_radiates_through_its_mouths():
    duct = build_component(ElementSpec(
        "neck", "duct", "air", (0.03, 0.02, 0.02),
        ports=(PortSpec("volume", "volume"),),
    ))
    assert duct.aperture is not None

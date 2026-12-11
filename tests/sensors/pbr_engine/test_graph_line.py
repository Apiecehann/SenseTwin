"""Line ports and distributed line supports."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    AssemblySpecError,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.junctions import (
    build_junctions,
)


def _line_port(**overrides) -> PortSpec:
    values = {
        "id": "rail", "kind": "line", "position": (0.0, 0.0, 0.0),
        "direction": (0.0, 1.0, 0.0), "length_m": 0.20, "samples": 8,
    }
    values.update(overrides)
    return PortSpec(**values)


def _plate(port: PortSpec | None = None) -> ElementSpec:
    return ElementSpec(
        "plate", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary="free", thickness_m=0.004, max_modes=3,
        ports=(port or _line_port(), PortSpec("center", "point")),
    )


def _spec(stiffness: float = 0.0) -> AssemblySpec:
    element = _plate()
    junctions = ()
    if stiffness:
        junctions = (
            JunctionSpec("bearing", "line_support", ("plate.rail",),
                         line_stiffness_n_m2=stiffness),
        )
    return AssemblySpec((element,), junctions, contact_ports=("plate.center",))


def test_a_line_port_has_one_channel_per_sample():
    component = build_component(_plate())
    mapping = component.port_maps["rail"]
    assert mapping.shape == (3, 8)
    assert np.all(np.isfinite(mapping))
    assert np.any(mapping != 0.0)


def test_line_support_raises_the_plate_frequencies():
    free = compile_assembly(_spec()).bank
    supported = compile_assembly(_spec(1.0e9)).bank
    assert supported.frequency_hz[0] > free.frequency_hz[0]


def _uniform_line_block(kind, stiffness, samples):
    ports = tuple(
        PortSpec(
            f"rail{index}", "line", direction=(0.0, 1.0, 0.0),
            length_m=0.20, samples=samples,
        )
        for index in range(1 if kind == "line_support" else 2)
    )
    elements = tuple(
        ElementSpec(
            f"plate{index}", "plate", "hardwood", (0.30, 0.20, 0.004),
            boundary="free", thickness_m=0.004, ports=(port,),
        )
        for index, port in enumerate(ports)
    )
    refs = tuple(
        f"{element.id}.{port.id}"
        for element, port in zip(elements, ports)
    )
    junction = JunctionSpec(
        "bearing", kind, refs, line_stiffness_n_m2=stiffness,
    )
    components = tuple(
        SimpleNamespace(
            element_id=element.id,
            M=np.eye(1),
            port_maps={port.id: np.full((1, samples), value)},
        )
        for element, port, value in zip(
            elements, ports, (1.0,) if kind == "line_support" else (1.0, 0.0)
        )
    )
    offsets = {element.id: index for index, element in enumerate(elements)}
    spec = AssemblySpec(elements, (junction,))
    return build_junctions(spec, components, offsets)


@pytest.mark.parametrize("samples", [2, 8, 32])
@pytest.mark.parametrize("kind", ["line_support", "line_contact"])
def test_uniform_line_motion_recovers_total_stiffness(kind, samples):
    density = 1000.0
    block = _uniform_line_block(kind, density, samples)
    assert block.K[0, 0] == pytest.approx(density * 0.20)


def test_a_line_port_needs_a_length():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(_line_port(length_m=None)),), ())


def test_a_line_port_needs_a_direction():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(_line_port(direction=(0.0, 0.0, 0.0))),), ())


def test_a_plate_line_must_lie_in_its_plane():
    with pytest.raises(AssemblySpecError):
        AssemblySpec((_plate(_line_port(direction=(0.0, 1.0, 0.1))),), ())


def test_a_line_port_is_rejected_on_a_shell():
    element = ElementSpec(
        "shell", "shell", "hardwood", (0.08, 0.12, 0.003),
        boundary="free", thickness_m=0.003,
        ports=(_line_port(),),
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), ())


def test_line_support_needs_a_line_port():
    element = _plate()
    junction = JunctionSpec(
        "bearing", "line_support", ("plate.center",),
        line_stiffness_n_m2=1.0e6,
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), (junction,))


def test_line_support_needs_positive_values():
    element = _plate()
    junction = JunctionSpec(
        "bearing", "line_support", ("plate.rail",),
        line_stiffness_n_m2=-1.0,
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), (junction,))


def test_line_values_are_rejected_on_another_junction():
    element = _plate()
    junction = JunctionSpec(
        "bearing", "support", ("plate.center",),
        line_stiffness_n_m2=1.0e6,
    )
    with pytest.raises(AssemblySpecError):
        AssemblySpec((element,), (junction,))

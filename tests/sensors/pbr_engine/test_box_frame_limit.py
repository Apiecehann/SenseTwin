"""What a plate's rim can and cannot do, and why the box's frame is not one.

The legacy family carried two ``frame`` rows whose pickup was ``1 - centre``.
That is a partition of the strike force at the tap, not a joint: the frame
rows were never coupled to the panel.

The plate element's own basis vanishes on the rim, so an element compiled on
its own has a node at every edge port. That is what the first test pins, and
it is why a scene has to ask for a boundary coordinate before an edge can
carry work. Two things follow, and both are stated here rather than assumed:
a rail tied to a *local* rim contact does carry work, because the contact
states a footprint and the edge gains a coordinate that moves it; and a
frame that would couple all four lid edges still has no expression, because
that needs corner compatibility rather than four independent edges. The box
canary stays at its recorded level for the second reason, not the first.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import STANDARD_GRAVITY
from sensetwin.sensors.audio.pbr_engine.material.si.catalog import (
    resolve_si_material,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    box_scene,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.contact_profile import (
    ContactProfile,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)

_MATERIAL = "hardwood"
_THICKNESS = 0.004
# The canary box: the top panel's two spans and the box height. The legacy
# frame row bridges one span, is half the box height wide, and bends with
# the panel gauge as its depth.
_BOX_DIMS = (0.18, 0.14, 0.10)


def _rail_load() -> float:
    """Half the top panel's weight, the symmetric pre-solve's share."""
    mat = resolve_si_material(_MATERIAL)
    mass = mat.density_kg_m3 * _BOX_DIMS[0] * _BOX_DIMS[1] * _THICKNESS
    return mass * STANDARD_GRAVITY / 2.0


def _panel(boundary: str) -> ElementSpec:
    return ElementSpec(
        "panel", "plate", _MATERIAL, (0.30, 0.20, _THICKNESS),
        boundary=boundary, thickness_m=_THICKNESS,
        ports=(
            PortSpec("middle", "point"),
            PortSpec("rim", "point", position=(0.15, 0.0, 0.0)),
            PortSpec("edge", "line", position=(0.0, 0.10, 0.0),
                     direction=(1.0, 0.0, 0.0), length_m=0.30),
        ),
        max_modes=6,
    )


@pytest.mark.parametrize("boundary", ["simply_supported", "clamped"])
def test_a_panel_rim_is_a_node_of_every_compiled_mode(boundary):
    component = build_component(_panel(boundary))
    assert np.max(np.abs(component.port_maps["middle"])) > 0.0
    assert np.max(np.abs(component.port_maps["rim"])) <= 1.0e-12
    assert np.max(np.abs(component.port_maps["edge"])) <= 1.0e-12


def _rail(box) -> AssemblySpec:
    span = _BOX_DIMS[1]
    width = _BOX_DIMS[2] / 2.0
    thickness = _THICKNESS
    rim = PortSpec("rim", "point", position=(_BOX_DIMS[0] / 2.0, 0.0, 0.0),
                   footprint_radius_m=thickness / 2.0)
    rail = ElementSpec(
        "rail", "beam", _MATERIAL, (span, width, thickness),
        boundary="clamped", max_modes=1,
        ports=(PortSpec("c", "point", position=(span / 2.0, 0.0, 0.0)),),
    )
    joint = JunctionSpec(
        "joint", "contact", ("top.rim", "rail.c"),
        contact_profile=ContactProfile(
            load_n=_rail_load(), radius_m=thickness / 2.0),
    )
    elements = tuple(
        replace(element, ports=element.ports + (rim,))
        if element.id == "top" else element
        for element in box.elements
    )
    return replace(box, elements=elements + (rail,),
                   junctions=box.junctions + (joint,))


def test_a_frame_rail_tied_to_a_local_rim_contact_carries_work():
    box = box_scene(dims_m=_BOX_DIMS, thickness_m=_THICKNESS)
    bank = compile_assembly(_rail(box)).bank
    labels = list(bank.labels)
    pickup = bank.per_event_pickup_gains[0]
    rail = [index for index, label in enumerate(labels)
            if label.endswith("beam_bend")]
    assert len(rail) == 1
    assert abs(float(pickup[rail[0]])) > 1.0e-12
    assert np.max(np.abs(pickup)) > 0.0

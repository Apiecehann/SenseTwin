"""A boundary port carries a static constraint coordinate, but only when named.

A plate's bending basis is a node on every edge, so a junction on the rim
exchanges no work. A named boundary line port receives a Craig-Bampton static
constraint coordinate: the plate's settlement when that edge wave moves by
one, the other boundary ports hold zero and the interior is free. The
coordinate has to be *lazy*: an assembly that names no boundary line port
must compile the bank it always compiled, because nothing consumes the
coordinate yet.
"""
from __future__ import annotations

import numpy as np

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    box_scene,
    compile_assembly,
    vessel_scene,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.elements import (
    build_component,
)

_EDGE = PortSpec("edge", "line", position=(0.0, 0.10, 0.0),
                 direction=(1.0, 0.0, 0.0), length_m=0.30)
_RIM = PortSpec("rim", "point", position=(0.15, 0.0, 0.0),
                footprint_radius_m=0.02)


def _plate(*ports: PortSpec, boundary: str = "simply_supported"):
    return ElementSpec(
        "panel", "plate", "hardwood", (0.30, 0.20, 0.004),
        boundary=boundary, thickness_m=0.004,
        ports=(PortSpec("middle", "point"),) + ports, max_modes=6,
    )


def _bearing(stiffness: float = 1.0e5) -> JunctionSpec:
    return JunctionSpec("bearing", "line_support", ("panel.edge",),
                        line_stiffness_n_m2=stiffness)


def test_an_unnamed_boundary_port_keeps_the_plate_bank():
    """Declaring a boundary port changes nothing until a junction names it."""
    plain = compile_assembly(AssemblySpec((_plate(),), ()))
    declared = compile_assembly(AssemblySpec((_plate(_EDGE),), ()))
    assert plain.diagnostics.n_modes == declared.diagnostics.n_modes
    assert (plain.diagnostics.n_coordinates
            == declared.diagnostics.n_coordinates)
    for name in ("frequency_hz", "rt60_s", "radiation_gain", "loss_eta"):
        np.testing.assert_array_equal(getattr(plain.bank, name),
                                      getattr(declared.bank, name))
    np.testing.assert_array_equal(plain.bank.per_event_pickup_gains,
                                  declared.bank.per_event_pickup_gains)
    assert (build_component(_plate(_EDGE)).M.shape[0]
            == build_component(_plate()).M.shape[0])


def test_the_box_adds_no_boundary_coordinate():
    """No box junction names a plate line port, so none is added."""
    scene = box_scene()
    compiled = compile_assembly(scene)
    built = sum(build_component(element).M.shape[0]
                for element in scene.elements)
    assert compiled.diagnostics.n_coordinates == built


def test_the_vessel_adds_only_its_named_rim_coordinates():
    scene = vessel_scene()
    compiled = compile_assembly(scene)
    built = sum(build_component(element).M.shape[0]
                for element in scene.elements)
    rim = scene.elements[1].rim_orders
    assert compiled.diagnostics.n_coordinates == built + len(rim)


def test_a_named_boundary_port_moves_the_edge_and_the_modes():
    free = build_component(_plate(_EDGE))
    named = build_component(_plate(_EDGE), frozenset({"edge"}))
    assert named.M.shape[0] == free.M.shape[0] + 1
    np.testing.assert_allclose(free.port_maps["edge"], 0.0, atol=1.0e-12)
    row = named.port_maps["edge"][-1]
    assert row.shape == (free.port_maps["edge"].shape[1],)
    assert np.all(row > 0.0), row

    spec = AssemblySpec((_plate(_EDGE),), (_bearing(),),
                        contact_ports=("panel.edge",))
    bare = AssemblySpec((_plate(_EDGE),), ())
    moved = compile_assembly(spec)
    still = compile_assembly(bare)
    assert moved.diagnostics.n_modes == still.diagnostics.n_modes + 1
    assert moved.bank.frequency_hz.size == still.bank.frequency_hz.size + 1
    shared = still.bank.frequency_hz.size
    assert not np.allclose(moved.bank.frequency_hz[:shared],
                           still.bank.frequency_hz)
    edge_modes = [index for index, label in enumerate(moved.bank.labels)
                  if "plate_edge" in label]
    assert edge_modes
    assert np.all(moved.bank.per_event_pickup_gains[0][edge_modes] != 0.0)


def test_the_boundary_coordinate_is_the_same_shape_twice():
    """The static constraint mode follows from the boundary conditions."""
    first = build_component(_plate(_EDGE), frozenset({"edge"}))
    second = build_component(_plate(_EDGE), frozenset({"edge"}))
    np.testing.assert_array_equal(first.port_maps["edge"],
                                  second.port_maps["edge"])
    np.testing.assert_array_equal(first.M, second.M)
    np.testing.assert_array_equal(first.K, second.K)


def test_a_clamped_edge_wave_also_moves():
    free = build_component(_plate(_EDGE, boundary="clamped"))
    named = build_component(_plate(_EDGE, boundary="clamped"),
                            frozenset({"edge"}))
    assert np.all(named.port_maps["edge"][-1] > 0.0)
    np.testing.assert_allclose(free.port_maps["edge"], 0.0, atol=1.0e-12)


def test_a_local_point_port_on_the_edge_moves():
    """A stated local footprint gives a rim point its own coordinate."""
    free = build_component(_plate(_RIM))
    named = build_component(_plate(_RIM), frozenset({"rim"}))
    assert named.M.shape[0] == free.M.shape[0] + 1
    assert named.port_maps["rim"][-1, 0] > 0.0
    np.testing.assert_allclose(free.port_maps["rim"], 0.0, atol=1.0e-12)

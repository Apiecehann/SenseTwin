"""Shared physical owners, measured contact pairs and stationary mounts."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityModes, CavityState, Port,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, ElementSpec, JunctionSpec, PortSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    Saddle,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.physical import (
    AcousticLoad, Anchor, DynamicContact, Ground, Mount, PhysicalGraph,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_bridge import Load
from test_instrument_graph import _graph


def _element(name="blade", z=-1.):
    ports = tuple(
        PortSpec(side, "point", position=(0., y, z * .01),
                 normal=(0., 0., z))
        for side, y in (("left", .024), ("right", -.024))
    )
    return ElementSpec(
        name, "plate", "hardwood", (.3, .2, .02), boundary="free",
        thickness_m=.02, rigid_body=True, vector_traction=True,
        max_modes=4, ports=ports,
    )


def _pair():
    structure = AssemblySpec((_element(), _element("floor", 1.)), ())
    left = DynamicContact("L", "blade.left", "floor.left")
    right = DynamicContact("R", "blade.right", "floor.right")
    return PhysicalGraph(structure, contacts=(left, right))


def test_two_tines_share_one_blade_and_one_floor():
    graph = _pair()
    assert len(graph.elements) == 2
    assert len(graph.ports) == 4
    assert [e.id for e in graph.contacts] == ["L", "R"]
    left, right = graph.contacts
    with pytest.raises(ValueError, match="duplicate contact"):
        replace(graph, contacts=(left, replace(left, id="R")))
    with pytest.raises(ValueError, match="duplicate connection"):
        replace(graph, contacts=(left, replace(right, id="L")))


def test_missing_inverted_or_self_contact():
    graph = _pair()
    left, _ = graph.contacts
    for other in ("ghost.left", "blade.right"):
        with pytest.raises(ValueError):
            replace(graph, contacts=(replace(left, second=other),))
    bad = AssemblySpec((_element(), _element("floor")), ())
    with pytest.raises(ValueError, match="opposing"):
        replace(graph, structure=bad)


def test_ground_becomes_glue_without_changing_input():
    fixed = JunctionSpec("fixture", "ground", ("blade.left",))
    graph = PhysicalGraph(AssemblySpec((_element(),), (fixed,)))
    ground, (mount,) = graph.supports()
    anchor, = ground.anchors
    assert anchor.position_m == (0., .024, -.01)
    assert anchor.normal == (0., 0., -1.)
    assert mount.edge.kind == "glue"
    assert mount.edge.ports == ("blade.left", "Ground.fixture")
    assert graph.junctions == ()
    assert graph.structure.junctions == (fixed,)


def _mounted():
    base = Ground((Anchor("base", (0., 0., 0.)),))
    ends = ("blade.left", "Ground.base")
    fixed = Mount(JunctionSpec("clamp", "glue", ends),
                  ("normal", "rotation_tangent_x"), (.01, .1))
    spring = JunctionSpec("foot", "spring", ("blade.right", ends[1]),
                          stiffness_n_m=20., damping_ns_m=.03)
    return PhysicalGraph(AssemblySpec((_element(),), ()), base,
                         (fixed, Mount(spring)))


def test_mounts_keep_independent_reaction_ids_and_si_offsets():
    graph = _mounted()
    _, (fixed, spring) = graph.supports()
    assert fixed.offsets == (.01, .1)
    assert spring.edge.damping_ns_m == .03
    duplicate = replace(fixed, edge=replace(fixed.edge, id="other"))
    with pytest.raises(ValueError, match="conflicting"):
        replace(graph, restraints=(fixed, duplicate))


def test_invalid_mount_channels_and_anchor_names():
    graph = _mounted()
    fixed, spring = graph.restraints
    bad = ("blade.left", "Ground.missing")
    for mount in (
        replace(fixed, offsets=(.1,)),
        replace(fixed, channels=("normal", "normal")),
        replace(fixed, edge=replace(fixed.edge, ports=bad)),
        replace(spring, channels=("rotation_normal",)),
        replace(spring, edge=replace(spring.edge, damping_ns_m=-1.)),
    ):
        with pytest.raises(ValueError):
            replace(graph, restraints=(mount,))
    with pytest.raises(ValueError, match="duplicate port"):
        replace(graph, ground=Ground(graph.ground.anchors * 2))


def test_anchor_orientation_is_checked():
    graph = _mounted()
    for normal in ((0., 1., 0.), (0., 0., 0.), (1., 0., 0.)):
        anchor = Anchor("base", (0., 0., 0.), normal)
        with pytest.raises(ValueError):
            replace(graph, ground=Ground((anchor,)))


def test_saddle_can_use_physical_vector_port_before_compilation():
    instrument = _graph()
    edge = Saddle("a", "blade.left", np.eye(3))
    graph = replace(_pair(), strings=instrument.strings, saddles=(edge,))
    assert graph.bodies == ()
    scalar = replace(_element(), vector_traction=False)
    with pytest.raises(ValueError, match="vector saddle"):
        replace(graph, contacts=(), structure=AssemblySpec((scalar,), ()))


def test_multiple_strings_share_a_single_dry_body():
    source = _graph()
    extra = replace(source.strings[0], name="B")
    passive = replace(source.saddles[0], string="B")
    source = replace(source, strings=(*source.strings, extra),
                     saddles=(passive, *source.saddles))
    graph = PhysicalGraph.from_instrument(source)
    body, = graph.bodies
    assert body.body is source.body
    assert graph.picks[0].pick is source.pick
    assert tuple(s.port for s in graph.saddles) == ("p", "p")
    other = replace(body, id="second", ports=())
    with pytest.raises(ValueError, match="duplicate body"):
        replace(graph, bodies=(body, other))


def test_load_identity_and_dimensions():
    wall = Port("wall", .01, np.ones(1))
    state = CavityState(CavityModes([0.], (wall,)))
    load = Load(state, np.ones((1, 2)))
    graph = PhysicalGraph.from_instrument(replace(_graph(), loads=(load,)))
    assert graph.loads[0].load is load
    other = AcousticLoad("other", "body", load)
    with pytest.raises(ValueError, match="duplicate acoustic"):
        replace(graph, loads=(*graph.loads, other))
    with pytest.raises(ValueError, match="mechanical data"):
        bad = replace(load, trace=np.ones((1, 3)))
        replace(graph, loads=(replace(other, load=bad),))
    with pytest.raises(ValueError, match="port count"):
        bad = replace(load, trace=np.ones((2, 2)))
        replace(graph, loads=(replace(other, load=bad),))


def test_incompatible_sampled_lines():
    a = PortSpec("a", "line", length_m=.1, samples=4)
    b = replace(a, id="b", samples=8)
    plate = replace(_element(), vector_traction=False, ports=(a, b))
    edge = JunctionSpec("join", "glue", ("blade.a", "blade.b"))
    with pytest.raises(ValueError, match="sample counts"):
        PhysicalGraph(AssemblySpec((plate,), (edge,)))


def test_string_identity_frames_and_materials():
    source = _graph()
    wire, = source.strings
    port, = source.ports
    for bad in (
        replace(source, strings=(replace(wire, name="body"),)),
        replace(source, strings=(replace(wire, kg_per_m=-1.),)),
        replace(source, ports=(replace(port, trace=np.ones((2, 2))),)),
        replace(source, saddles=()),
        replace(source, saddles=source.saddles * 2),
        replace(source, saddles=(Saddle("a", "p", -np.eye(3)),)),
        replace(source, pick=replace(source.pick, node=wire.spans)),
    ):
        with pytest.raises(ValueError):
            PhysicalGraph.from_instrument(bad)

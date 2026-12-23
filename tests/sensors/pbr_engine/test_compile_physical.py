"""End-to-end checks of structural and joint graph compilation."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec, JunctionSpec, PhysicalGraph, compile_assembly,
    compile_physical,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.component_cache import (
    ComponentBuildCache,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.physical import (
    Anchor, Fixed, Interaction, Mount,
)
from test_instrument_graph import _graph, _advance
from test_physical_graph import _element, _mounted, _pair


def _reference(graph):
    return compile_physical(graph).assembly.reference


def test_inline_fixed_matches_explicit_mount():
    hold = JunctionSpec("fix", "glue", ("blade.left", "Fixed.fix"))
    spec = AssemblySpec((_element(),), (hold,), ("blade.right",))
    graph = PhysicalGraph(spec)
    ground, mounts = graph.supports()
    explicit = PhysicalGraph(replace(spec, junctions=()), ground, mounts)
    legacy = compile_assembly(spec)
    modern = compile_physical(explicit).assembly
    assert legacy is compile_physical(graph).assembly
    assert modern is compile_physical(explicit).assembly
    assert modern.diagnostics.rank == 1
    assert modern.diagnostics.grounded
    assert modern.radiation_source is modern.bank.radiation_source
    np.testing.assert_allclose(modern.bank.frequency_hz,
                               legacy.bank.frequency_hz)
    np.testing.assert_allclose(modern.reference.constraints,
                               legacy.reference.constraints)


def test_restrained_displacement_and_angular_reaction():
    graph = _mounted()
    ref = _reference(graph)
    np.testing.assert_allclose(ref.constraints @ ref.equilibrium, [.01, .1])
    np.testing.assert_allclose(ref.constraints @ ref.basis, 0, atol=1e-12)
    np.testing.assert_allclose(ref.constraints @ ref.modes, 0, atol=1e-12)
    assert not ref.equilibrium.flags.writeable
    assert not ref.modes.flags.writeable
    fixed, = graph.restraints[:1]
    ref = _reference(replace(graph, restraints=(fixed,)))
    w = ref.wrenches(ref.constraints.T @ [2., 3.])
    np.testing.assert_allclose(w["base"], [0, 0, 2, 3.048, 0, 0],
                               atol=1e-12)


def _spring(owner, anchor, stiffness=1000.):
    ends = (owner + ".left", "Fixed." + anchor)
    return Mount(JunctionSpec(owner + "_foot", "spring", ends,
                              stiffness_n_m=stiffness, damping_ns_m=.3))


def test_preloaded_spring_and_opposite_reactions():
    graph = _mounted()
    fixed = Mount(graph.restraints[0].edge, offsets=(.001,))
    spring = replace(_spring("blade", "floor"), offsets=(.003,))
    ground = Fixed((*graph.fixed.anchors, Anchor("floor", (0.,) * 3)))
    graph = replace(graph, fixed=ground, restraints=(fixed, spring))
    ref = _reference(graph)
    w = ref.wrenches()
    assert w["floor"][2] == pytest.approx(-2.)
    np.testing.assert_allclose(w["floor"] + w["base"], 0, atol=1e-8)
    assert ref.supports[1].damping == .3
    other = replace(graph, restraints=(fixed,))
    assert _reference(other) is not ref


def test_spring_bias_sets_equilibrium_without_removing_coordinates():
    graph = _mounted()
    spring = replace(_spring("blade", "base", 1e5), offsets=(.002,))
    ref = _reference(replace(graph, restraints=(spring,)))
    trace, = ref.supports
    np.testing.assert_allclose(trace.rows @ ref.equilibrium, [.002])
    np.testing.assert_allclose(ref.wrenches()["base"], 0, atol=1e-8)
    velocity = trace.rows[0]
    w = ref.wrenches(velocity=velocity)
    expected = .3 * np.dot(velocity, velocity)
    assert w["base"][2] == pytest.approx(expected)


def test_shared_fixed_has_no_cross_mobility():
    graph = _pair()
    mounts = (_spring("blade", "base", 1e5), _spring("floor", "base", 2e5))
    graph = replace(graph, fixed=_mounted().fixed, restraints=mounts)
    compiled = compile_physical(graph, ComponentBuildCache())
    assert compiled.contacts == graph.contacts
    assembly = compiled.assembly
    assert assembly.diagnostics.rank == 0
    a, b = assembly.reference.supports
    modes = assembly.reference.modes
    omega = 2 * np.pi * assembly.bank.frequency_hz
    assert len(omega) > 2
    cross = ((a.rows @ modes) / omega**2) @ (b.rows @ modes).T
    np.testing.assert_allclose(cross, 0, atol=1e-14)


def test_inconsistent_dependent_constraints_fail():
    graph = _mounted()
    left = _element().ports[0]
    element = replace(_element(), ports=(left, replace(left, id="right")))
    spec = AssemblySpec((element,), ())
    right = Mount(JunctionSpec("second", "glue",
                               ("blade.right", "Fixed.base")))
    graph = replace(graph, structure=spec,
                    restraints=(graph.restraints[0], right))
    with pytest.raises(ValueError, match="inconsistent"):
        compile_physical(graph)


def test_shared_modal_bridge_uses_joint_instrument():
    source = _graph()
    passive = replace(source.strings[0], name="other")
    link = replace(source.saddles[0], string="other")
    source = replace(source, strings=(*source.strings, passive),
                     saddles=(link, *source.saddles))
    graph = PhysicalGraph.from_instrument(source)
    compiled = compile_physical(graph)
    assert compiled.assembly is None
    result = compiled.instrument
    assert result.body is source.body
    assert result.coordinates["other"].index == 1
    first, second = result.strings
    np.testing.assert_allclose(first.bridge, second.bridge)
    solver, _ = _advance(result, [1e-6, 0.])
    other = result.coordinates["other"].interior
    assert np.linalg.norm(solver.v[other]) > 0


def test_structural_saddle_samples_same_reduction():
    source = _graph()
    saddle = replace(source.saddles[0], port="blade.left")
    graph = PhysicalGraph(
        AssemblySpec((_element(),), ()), strings=source.strings,
        saddles=(saddle,), picks=(Interaction("pick", source.pick),),
    )
    compiled = compile_physical(graph)
    linear = compiled.assembly
    expected = linear.port_vector_frames[saddle.port]
    expected = expected @ linear.port_vectors[saddle.port].T
    np.testing.assert_allclose(compiled.instrument.strings[0].bridge,
                               expected)
    with pytest.raises(ValueError, match="one pick"):
        compile_physical(replace(graph, picks=()))

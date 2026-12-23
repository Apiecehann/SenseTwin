"""Power-conjugate support kinematics on a free plate."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    Anchor, AssemblySpec, ElementSpec, Fixed, JunctionSpec, Mount,
    PhysicalGraph, PortSpec, PrescribedMotion, compile_physical,
)
from sensetwin.sensors.audio.pbr_engine.physics.group.namespace import (
    namespaced,
)
from test_physical_graph import _element, _mounted


def _moving():
    graph = _mounted()
    mount, _ = graph.restraints
    endpoints = ("blade.left", "PrescribedMotion.base")
    edge = replace(mount.edge, ports=endpoints)
    return replace(graph, fixed=Fixed(),
                   restraints=(replace(mount, edge=edge, offsets=()),),
                   prescribed=PrescribedMotion(graph.fixed.anchors))


def _ref(graph):
    return compile_physical(graph).assembly.reference


def _rest(ref):
    n = ref.motion_modes.shape[1]
    return np.zeros(n), np.zeros(n), np.zeros_like(ref.equilibrium)


def _history():
    sample = np.zeros((3, 6))
    sample[:, 2] = [.001, .2, 5.]
    sample[:, 3] = [.002, .3, 7.]
    return {"base": sample}


def test_prescribed_glue_respects_rigid_arm_and_virtual_work():
    graph = _moving()
    ref = _ref(graph)
    trace, = ref.supports
    drives = _history()
    state = ref.response(*_rest(ref), drives)
    motion = np.stack((state.displacement, state.velocity, state.acceleration))
    expected = drives["base"] @ trace.wrench
    np.testing.assert_allclose(motion @ trace.rows.T, expected, atol=1e-8)
    force = ref.mass @ state.acceleration + ref.damping @ state.velocity
    force += ref.stiffness @ state.displacement
    np.testing.assert_allclose(ref.motion_modes.T @ force, 0, atol=1e-7)
    power = state.velocity @ force
    assert state.input_power_w == pytest.approx(power)
    assert state.input_power_w == pytest.approx(
        -state.wrenches["base"] @ drives["base"][1])
    assert ref is _ref(graph)
    for matrix in (ref.mass, ref.stiffness, ref.damping):
        assert not matrix.flags.writeable


def test_velocity_and_acceleration_are_required():
    ref = _ref(_moving())
    for invalid in (None, {}, {"base": np.zeros((2, 6))},
                    {"base": np.full((3, 6), np.nan)}):
        with pytest.raises(ValueError):
            ref.response(*_rest(ref), invalid)
    with pytest.raises(ValueError, match="prescribed"):
        ref.wrenches()


def test_moving_spring_responds_to_relative_motion():
    graph = _moving()
    mount, = graph.restraints
    edge = replace(mount.edge, kind="spring", stiffness_n_m=300.,
                   damping_ns_m=2.)
    ref = _ref(replace(graph, restraints=(Mount(edge),)))
    trace, = ref.supports
    drives = _history()
    state = ref.response(*_rest(ref), drives)
    offset, velocity, _ = drives["base"] @ trace.wrench
    expected = -300*offset - 2*velocity
    np.testing.assert_allclose(state.wrenches["base"], trace.wrench @ expected)
    assert state.input_power_w == pytest.approx(-velocity @ expected)
    np.testing.assert_allclose(ref.mass @ state.acceleration,
                               -trace.rows.T @ expected, atol=1e-9)


def test_prescribed_midpoint_work_balances_energy_and_damping():
    ref = _ref(_moving())
    dt = 2e-5
    drives = _history()
    drives["base"][0] = dt/2 * drives["base"][1]
    drives["base"][2] = 0
    step = ref.advance(*_rest(ref), drives, dt)
    initial = drives["base"].copy()
    initial[0] = 0
    start = ref.response(*_rest(ref), {"base": initial})
    drives["base"][0] *= 2
    end = ref.response(step.displacement, step.velocity,
                       np.zeros_like(ref.equilibrium), drives)
    loss = dt * step.midpoint.velocity @ ref.damping @ step.midpoint.velocity
    energy = _energy(ref, end) - _energy(ref, start)
    assert step.input_work_j == pytest.approx(energy + loss, abs=1e-11)


def _energy(ref, state):
    q, v = state.displacement, state.velocity
    return (q @ ref.stiffness @ q + v @ ref.mass @ v) / 2


def test_unwired_support_does_not_block_external_force():
    graph = _moving()
    ref = _ref(replace(graph, restraints=()))
    x, u, _ = _rest(ref)
    f = np.ones_like(ref.equilibrium)
    state = ref.response(x, u, f)
    assert not state.wrenches
    np.testing.assert_allclose(ref.mass @ state.acceleration, f, atol=1e-8)


def test_fixed_group_anchor_has_reaction_without_work():
    edge = JunctionSpec("hold", "glue", ("blade.left", "Fixed.wall"))
    spec = namespaced("a", AssemblySpec((_element(),), (edge,)))
    ref = _ref(PhysicalGraph(spec))
    x, u, _ = _rest(ref)
    step = ref.advance(x, u, ref.constraints[0], None, 1e-4)
    assert abs(step.midpoint.wrenches["a.wall"][2]) == pytest.approx(1.)
    assert step.input_work_j == 0.


def test_acoustic_area_is_not_a_mechanical_restraint():
    for kind in ("air_column", "air_volume", "duct"):
        port = PortSpec("area", "area")
        air = ElementSpec("air", kind, "air", (.1, .1, .1), ports=(port,))
        edge = JunctionSpec("hold", "glue", ("air.area", "Fixed.wall"))
        spec = AssemblySpec((air,), (edge,))
        with pytest.raises(ValueError, match="mechanical owner"):
            PhysicalGraph(spec)

        support = JunctionSpec("foot", "support", ("air.area",),
                               stiffness_n_m=100.)
        with pytest.raises(ValueError, match="mechanical owner"):
            PhysicalGraph(replace(spec, junctions=(support,)))


def test_inconsistent_prescribed_velocity_is_rejected():
    graph = _moving()
    left = _element().ports[0]
    blade = replace(_element(), ports=(left, replace(left, id="right")))
    fixed = Fixed((Anchor("wall", left.position),))
    edge = JunctionSpec("hold", "glue", ("blade.right", "Fixed.wall"))
    graph = replace(graph, structure=AssemblySpec((blade,), ()), fixed=fixed,
                    restraints=(*graph.restraints, Mount(edge)))
    ref = _ref(graph)
    sample = np.zeros((3, 6))
    sample[1, 2] = .01
    with pytest.raises(ValueError, match="inconsistent prescribed"):
        ref.response(*_rest(ref), {"base": sample})


def test_motion_never_falls_back_to_fixed_in_instrument_solver():
    from test_instrument_graph import _graph

    source = _graph()
    saddle = replace(source.saddles[0], port="blade.right")
    graph = replace(_moving(), strings=source.strings, saddles=(saddle,))
    with pytest.raises(ValueError, match="cannot accept prescribed"):
        compile_physical(graph)

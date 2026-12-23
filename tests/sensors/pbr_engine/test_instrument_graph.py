"""Named string junctions and work-conjugate assembly maps."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState,
    Rectangle,
    box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph import (
    AssemblySpec,
    ElementSpec,
    JunctionSpec,
    PortSpec,
    compile_assembly,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.instrument import (
    BridgePort,
    InstrumentGraph,
    PickContact,
    Saddle,
    StringElement,
    compile_instrument,
    dry_body,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_bridge import (
    Bridge,
    Load,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Body


def _advance(compiled, travel):
    from sensetwin.sensors.audio.pbr_engine.render.string_session import (
        StringSession,
    )
    from test_string_session import DATA, DISTANCES, SOURCE

    tip = [0., .01, 0.]
    stream = StringSession(
        compiled.body, compiled.strings, compiled.pick, tip,
        exterior=DATA, sources=[SOURCE], distances_m=DISTANCES,
        outward_trace=np.ones((1, len(compiled.body.omega))),
        cavities=compiled.loads,
    )
    step = stream.render(0, [travel], [tip]).intervals[0]
    return stream._state.bridge, step


def _graph():
    body = Body(np.array([440., 770.]), np.ones(2))
    string = StringElement("a", .65, .001, 60., 1e4, 1e-5, 2., 3)
    port = BridgePort("p", np.array([[1., 2.], [2., 3.], [4., 1.]]))
    link = Saddle("a", "p", np.eye(3))
    pick = PickContact("a", 1, .001, 50., .1, .01)
    return InstrumentGraph(body, (string,), (port,), (link,), pick)


def _bridge(compiled):
    return Bridge(compiled.body, compiled.strings, compiled.pick,
                  [0., .01, 0.], compiled.loads)


def test_single_string_reuses_linear_graph_without_radiation_loss():
    ports = (
        PortSpec("p", "point", position=(0., 0., .01), radius_m=.01),
        PortSpec("g", "point", position=(0., 0., -.01),
                 normal=(0., 0., -1.), radius_m=.01),
    )
    plate = ElementSpec(
        "b", "plate", "hardwood", (.3, .2, .02), boundary="free",
        thickness_m=.02, rigid_body=True, vector_traction=True,
        max_modes=4, ports=ports,
    )
    ground = JunctionSpec("mount", "glue", ("b.g", "Fixed.mount"))
    linear = compile_assembly(AssemblySpec((plate,), (ground,), ("b.p",)))
    body = dry_body(linear)
    bank = linear.bank
    np.testing.assert_allclose(
        2 * body.decay_per_s + bank.radiation_resistance,
        body.omega * bank.loss_eta,
    )
    port = BridgePort.from_assembly(linear, "b.p")
    graph = replace(_graph(), body=body, ports=(port,),
                    saddles=(Saddle("a", "b.p", np.eye(3)),))
    result = compile_instrument(graph)
    expected = linear.port_vector_frames["b.p"] @ linear.port_vectors["b.p"].T
    np.testing.assert_allclose(result.strings[0].bridge, expected)
    assert _bridge(result).mesh.modes == len(body.omega)


def test_reordered_saddles_share_body_and_preserve_power():
    graph = _graph()
    other = replace(graph.strings[0], name="b", spans=4)
    port = BridgePort("q", graph.ports[0].trace * 2)
    frame = np.roll(np.eye(3), 1, axis=0)
    graph = replace(
        graph, strings=(*graph.strings, other), ports=(*graph.ports, port),
        saddles=(Saddle("b", "q", frame), *graph.saddles),
        pick=replace(graph.pick, string="b", node=3),
    )
    result = compile_instrument(graph)
    solver = _bridge(result)
    a, b = result.coordinates.values()
    assert (a.interior, b.interior) == (slice(2, 8), slice(8, 17))
    assert (a.nut, b.nut) == (17, 18)
    assert result.pick.string == b.index == 1
    np.testing.assert_array_equal(solver.node, np.eye(19)[14:17])
    v = np.array([.2, -.7])
    f = np.array([-.6, .3, .4])
    modal_force = result.strings[1].bridge.T @ f
    assert f @ frame @ port.trace @ v == pytest.approx(v @ modal_force)
    solver, _ = _advance(result, [1e-6, 0.])
    assert np.linalg.norm(solver.v[b.interior]) > 0


def test_invalid_topologies():
    graph = _graph()
    for invalid in (
        replace(graph, strings=graph.strings * 2),
        replace(graph, ports=graph.ports * 2),
        replace(graph, saddles=()),
        replace(graph, saddles=graph.saddles * 2),
        replace(graph, saddles=(Saddle("a", "missing", np.eye(3)),)),
        replace(graph, saddles=(Saddle("a", "p", -np.eye(3)),)),
        replace(graph, saddles=(Saddle("a", "p", 2 * np.eye(3)),)),
        replace(graph, pick=replace(graph.pick, string="unknown")),
        replace(graph, pick=replace(graph.pick, node=3)),
    ):
        with pytest.raises(ValueError):
            compile_instrument(invalid)


def test_load_ownership_and_shape():
    graph = _graph()
    patch = Rectangle("wall", (0, 0, 0), (0, .1, .1))
    state = CavityState(box_modes((.4, .3, .2), 600, [patch]))
    load = Load(state, np.ones((1, 2)))
    result = compile_instrument(replace(graph, loads=(load,)))
    assert result.loads[0].state is load.state
    _, step = _advance(result, [1e-6])
    assert step.acoustic_work_j[0] > 0
    with pytest.raises(ValueError, match="duplicate"):
        compile_instrument(replace(graph, loads=(load, load)))
    bad = replace(load, trace=np.ones((1, 3)))
    with pytest.raises(ValueError, match="mechanical data"):
        compile_instrument(replace(graph, loads=(bad,)))

"""The A05 preview can add passive strings without changing the drive."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench import empirical_a05 as empirical
from sensetwin.envs.sim2real_bench.aud05_graph import (
    geometry, reference_soundbox as soundbox,
)
from sensetwin.envs.sim2real_bench.aud05_sensing import node_frame
from sensetwin.envs.sim2real_bench.empirical_a05 import (
    instrument, shared_bridge,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Mesh
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    Shaft, restore, shaft_rate,
)

from tests.envs.graph_reference_grid import passive_j


def _context():
    joint = NS(torch=np.array([[0.12]]))
    ukulele = NS(data=NS(joint_pos=joint))
    return NS(scene={"ukulele": ukulele}, target_hz=440, initial_cents=0)


def test_shared_configuration():
    solo = instrument(_context())
    shared = shared_bridge(_context())
    assert shared.reference != solo.reference
    assert shared.sources[0].reference == shared.reference
    assert shared.pick == solo.pick
    assert shared.tension_n_rad == solo.tension_n_rad
    active, passive = shared.strings
    assert active.preload_n == solo.driven().preload_n == passive.preload_n
    assert passive.kg_per_m == active.kg_per_m * 1.03
    np.testing.assert_array_equal(active.bridge, passive.bridge)
    rate = shaft_rate(shared.strings, shared.pick, shared.tension_n_rad)
    assert rate[0] > 0
    assert rate[1] == 0


def _pluck(model):
    start = np.array([0, -0.002, 0.00065])
    tips = np.linspace(start, start + [0, 0.004, 0], 801)[1:]
    nuts = np.zeros((len(tips), len(model.strings)))
    recorder = model.recorder(start, retain=True)
    block = recorder.render(0, nuts, tips)
    assert block.audit().balanced
    assert block.closing.radiated_j > 0
    assert block.pressure_pa.any()
    assert block.audit().actuator_j == 0
    shaft = Shaft(model.reference, model.tension_n_rad, np.zeros(5), 200)
    payload, digest = recorder.finish(len(tips), shaft=shaft)
    session, travel, blade = restore(payload, digest, len(tips))
    first = session.render(0, travel[:301], blade[:301])
    last = session.render(301, travel[301:], blade[301:])
    replay = np.vstack([first.pressure_pa, last.pressure_pa])
    np.testing.assert_array_equal(replay, block.pressure_pa)
    return block, session._state.bridge


def _isolated(shared):
    # Reserve one dry coordinate exclusively for the passive saddle.
    active, passive = shared.strings
    pad = ((0, 0), (0, 1))
    body = replace(shared.body, omega=np.append(shared.body.omega, 2000),
                   decay_per_s=np.append(shared.body.decay_per_s, 20))
    cavity, = shared.cavities
    trace = np.pad(active.bridge, pad)
    isolated = np.zeros_like(trace)
    isolated[1, -1] = 1
    return replace(
        shared, body=body, graph=None,
        outward_trace=np.pad(shared.outward_trace, pad),
        cavities=(replace(cavity, trace=np.pad(cavity.trace, pad)),),
        strings=(replace(active, bridge=trace),
                 replace(passive, bridge=isolated)),
    )


def _passive_storage(model, block, bridge):
    active, passive = model.strings
    dry = replace(model.body, omega=np.zeros_like(model.body.omega))
    energy = passive_j(Mesh(dry, (passive,)), bridge)
    driven = Mesh(model.body, (active,))
    end = driven.ndof
    np.testing.assert_array_equal(bridge.q[-2:], 0.)
    q = np.r_[bridge.q[:end], bridge.q[-2]]
    mechanical = driven.stored_j(q, bridge.v[:end]) + energy
    mechanical += model.pick.stored_j(bridge.node @ bridge.q - bridge.tip)
    cavity, exterior = bridge.loads
    closing = mechanical + cavity.state.energy_j + exterior.state.stored_j
    audit = block.audit()
    assert audit.opening_j == 0
    assert audit.contact_j > 0
    np.testing.assert_allclose(closing, audit.closing_j, rtol=1e-12, atol=0)
    audit = replace(audit, closing_j=closing,
                    radiated_j=exterior.state.radiated_j)
    assert audit.balanced
    return energy


def test_passive_response_requires_bridge():
    shared = shared_bridge(_context())
    control = _isolated(shared)
    active, passive = shared.strings
    end = slice(active.spans, None)
    connected, bridge = _pluck(shared)
    isolated, separate = _pluck(control)
    assert np.any(connected.tension_n.ravel()[end] != passive.preload_n)
    np.testing.assert_array_equal(
        isolated.tension_n.ravel()[end], passive.preload_n,
    )
    energy = _passive_storage(shared, connected, bridge)
    np.testing.assert_allclose(energy, 2.5045902783e-10, rtol=1e-8, atol=0)
    assert _passive_storage(control, isolated, separate) == 0


@pytest.fixture(scope="module")
def evidence():
    model = shared_bridge(_context())
    start = np.array([0, -0.002, 0.00065])
    recorder = model.recorder(start, retain=True)
    recorder.render(0, np.zeros((1, 2)), start[None, :])
    return recorder.finish(1)


def test_graph_evidence(evidence):
    with np.load(BytesIO(evidence[0])) as raw:
        assert raw["version"] == 4
        assert raw["first_contact"] == "A"
        assert raw["precision"] == "strict-fp64"
        assert "string.0.bridge" not in raw
        assert "string.1.bridge" not in raw
    session, _, _ = restore(*evidence, 1)
    graph = session.graph
    assert [s.name for s in graph.strings] == ["A", "B"]
    assert graph.pick.string == "A"
    assert [edge.port for edge in graph.saddles] == ["bridge", "bridge"]
    _, frame = node_frame(1.)
    np.testing.assert_array_equal(graph.saddles[1].frame, frame)
    assert graph.ports[0].name == "bridge"


@pytest.mark.parametrize(("key", "value"), [
    ("precision", "fp32"), ("algorithm", "trial26"),
    ("pick.string", 0), ("string.1.name", "A"),
    ("saddle.0.port", "unknown"), ("bridge.0.name", "other"),
    ("saddle.1.frame", np.zeros((3, 3))),
    ("string.0.bridge", np.ones((3, 4))),
])
def test_reject_graph_corruption(evidence, key, value):
    with np.load(BytesIO(evidence[0])) as raw:
        data = dict(raw)
    data[key] = value
    stream = BytesIO()
    np.savez(stream, **data)
    payload = stream.getvalue()
    with pytest.raises(ValueError):
        restore(payload, sha256(payload).hexdigest(), 1)


def test_solo_pluck():
    _pluck(instrument(_context()))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("cutoff", [1100, 1800])
def test_physical_balance(monkeypatch, shared, cutoff):
    box = soundbox(cutoff_hz=cutoff)
    monkeypatch.setattr(empirical, "soundbox", lambda: box)
    model = empirical.settled(35., sympathetic=shared)
    state = model.equilibrium
    wire = model.driven()
    n = len(model.strings)
    assert len(model.body.omega) > 4
    assert len(model.body.omega) == len(box.modal.body.omega)
    assert model.body.omega[-1] == 0
    assert np.linalg.matrix_rank(wire.bridge) == 3
    assert np.linalg.norm(state.saddle_m) > 0
    stiffness = model.body.omega**2
    np.testing.assert_allclose(
        stiffness * state.displacement, -n * 35 * wire.bridge[0],
        rtol=1e-12, atol=1e-14,
    )
    axis = node_frame(1.)[1][0]
    stretch = state.take_up_m + axis @ state.saddle_m
    tension = stretch * wire.axial_rigidity_n / wire.length_m
    np.testing.assert_allclose(tension, 35., rtol=1e-14)
    cavity, = model.cavities
    modes = cavity.state.modes
    assert modes.area_m2[1] == pytest.approx(np.pi * geometry().radius**2)
    inward = modes.area_m2 @ cavity.trace
    outward = model.exterior.area_m2 @ model.outward_trace
    np.testing.assert_allclose(inward, -outward, rtol=1e-14)
    assert abs(inward @ state.displacement) < 1e-18


def test_geometry_and_resolution():
    from sensetwin.sensors.audio.pbr_engine.physics.graph.soundbox import (
        reduce_box,
    )

    box = geometry()
    baseline = soundbox()
    lighter = reduce_box(
        replace(box, masses=()), cells=48, cutoff_hz=1800,
        vent_length=box.top + 1.7 * box.radius, vent_decay=35.,
    )
    assert lighter.modal.body.omega[0] > baseline.modal.body.omega[0]
    assert baseline.volume == pytest.approx(.00182, rel=.01)
    refined = soundbox(cells=52)
    np.testing.assert_allclose(
        baseline.modal.body.omega[:3], refined.modal.body.omega[:3],
        rtol=1e-4,
    )

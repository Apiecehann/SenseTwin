"""The A05 preview can add passive strings without changing the drive."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sensetwin.envs.sim2real_bench.empirical_a05 import (
    instrument, shared_bridge,
)
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    Shaft, restore, shaft_rate,
)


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
    assert block.audit().actuator_j == 0
    shaft = Shaft(model.reference, model.tension_n_rad, np.zeros(5), 200)
    payload, digest = recorder.finish(len(tips), shaft=shaft)
    session, travel, blade = restore(payload, digest, len(tips))
    first = session.render(0, travel[:301], blade[:301])
    last = session.render(301, travel[301:], blade[301:])
    replay = np.vstack([first.pressure_pa, last.pressure_pa])
    np.testing.assert_array_equal(replay, block.pressure_pa)
    return last.tension_n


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


def test_passive_response_requires_bridge():
    shared = shared_bridge(_context())
    control = _isolated(shared)
    active, passive = shared.strings
    end = slice(active.spans, None)
    assert np.any(_pluck(shared).ravel()[end] != passive.preload_n)
    np.testing.assert_array_equal(
        _pluck(control).ravel()[end], passive.preload_n,
    )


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
    np.testing.assert_array_equal(graph.saddles[1].frame, np.eye(3))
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

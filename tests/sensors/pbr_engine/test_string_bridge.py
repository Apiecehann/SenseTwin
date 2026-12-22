"""Work, release, sympathetic vibration and retuning regressions."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState, Rectangle, box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.physics.exterior_fit import (
    LossSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_bridge import (
    Load,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_mesh import Body, String
from sensetwin.sensors.audio.pbr_engine.physics.string_pick import Pick

BODY = Body([2 * np.pi * 130], [3.])
WIRE = String(.5, .005, 50., 12000., .001, 1., 8, [[.1], [6.], [3.]])
PICK = Pick(0, 4, .002, 400., .12, .04)
START = np.array([0., -.004, .001])
END = np.array([.0001, .004, .001])
DT = 1 / 48000


def session(wires=(WIRE,), pick=PICK, start=START, loads=(), scale=1):
    from sensetwin.sensors.audio.pbr_engine.render.string_session import (
        StringSession,
    )

    source = LossSource("structural", "BODY viscous damping", False)
    data = piston(np.linspace(100, 1000, 16), .1 / np.sqrt(np.pi), [1])
    body = Body(np.array(BODY.omega)/scale, np.array(BODY.decay_per_s)/scale)
    return StringSession(
        body, wires, pick, start, exterior=data, sources=[source],
        outward_trace=[[3.]], distances_m=[[1.]], cavities=loads,
    )


def pluck(wires=(WIRE,), scale=1, pick=PICK, loads=()):
    # Slow the mechanical system by n at the fixed sample rate.
    wires = [replace(w, kg_per_m=w.kg_per_m*scale**2,
                     decay_per_s=w.decay_per_s/scale,
                     bridge=np.array(w.bridge)/scale) for w in wires]
    pick = replace(pick, slip_m_s=pick.slip_m_s/scale)
    stream = session(wires, pick, START, loads, scale)
    steps = np.linspace(START, END, 192*scale + 1)[1:]
    log = stream.render(0, np.zeros((len(steps), len(wires))), steps)
    assert np.max(abs(log.intervals[-1].pick_force_n)) == 0.
    return stream, list(log.intervals)


def balance(stream, log):
    model = stream._state.bridge
    external = sum(s.pick_work_j + s.tuning_work_j for s in log)
    loss = sum(s.sliding_j + s.damping_j for s in log)
    acoustic = sum(sum(s.acoustic_work_j) for s in log)
    assert model.energy_j + loss + acoustic == pytest.approx(
        external, rel=1e-8, abs=1e-13,
    )
    return external


def test_pick_work_and_refinement():
    work = []
    for k in (200., 400., 800.):
        model, log = pluck(pick=replace(PICK, stiffness_n_m=k))
        work.append(balance(model, log))
        assert sum(s.sliding_j for s in log) > 0
        speeds = model._state.bridge.v[1:].reshape(-1, 3)
        assert np.all(np.max(abs(speeds), axis=0))
    assert 0 < work[0] < work[1] < work[2]
    fine = [balance(*pluck(scale=n)) for n in (2, 4)]
    assert abs(fine[1] - fine[0]) < abs(fine[0] - work[1])
    assert fine[1] == pytest.approx(fine[0], rel=.001)


def test_sustain():
    model, log = pluck()
    initial = model._state.bridge.energy_j
    tail = model.render(192, np.zeros((1200, 1)), [END]*1200)
    after = list(tail.intervals)
    assert not any(np.any(s.pick_force_n) for s in after)
    assert not any(s.pick_work_j for s in after)
    assert model._state.bridge.energy_j < initial
    balance(model, log + after)


def sympathetic(preload):
    model, log = pluck((WIRE, replace(WIRE, preload_n=preload)))
    pickup = model._state.bridge.mesh.nodes[1][3]
    trace = []
    for _ in range(3600):
        block = model.render(model.position, [[0., 0.]], [END])
        log.append(block.intervals[0])
        trace.append(pickup @ model._state.bridge.q)
    balance(model, log)
    return np.linalg.norm(trace)


def test_sympathetic():
    coupled, detuned = sympathetic(50.), sympathetic(80.)
    assert coupled > 2 * detuned > 0.


def test_interior_and_exterior_work():
    patch = Rectangle("wall", (0, 0, 0), (0, .1, .1))
    state = CavityState(box_modes((.4, .3, .2), 600, [patch]))
    load = Load(state, [[-3.]])
    model, log = pluck(loads=(load,))
    inside, air = model._state.bridge.loads
    outside = air.state
    state = inside.state
    export = outside.stored_j + outside.radiated_j
    assert export > 0
    assert sum(s.acoustic_work_j[1] for s in log) == pytest.approx(
        export, rel=1e-9, abs=1e-20,
    )
    balance(model, log)
    assert state.energy_j > 0
    assert sum(s.acoustic_work_j[0] for s in log) == pytest.approx(
        state.energy_j, rel=1e-9, abs=1e-20,
    )
    with pytest.raises(ValueError, match="duplicate"):
        session(loads=(load, load))


def test_evidence():
    with pytest.raises(ValueError, match="properties"):
        pluck((replace(WIRE, bending_nm2=0.),))
    with pytest.raises(ValueError, match="nonfinite"):
        pluck(pick=replace(PICK, stiffness_n_m=np.nan))
    with pytest.raises(ValueError, match="incomplete"):
        pluck((replace(WIRE, bridge=[[1.]]),))


def pitch(y):
    y = np.array(y)
    crossings = np.flatnonzero((y[:-1] <= 0) & (y[1:] > 0))
    return 1 / (DT * np.diff(crossings).mean())


def test_tuning_during_sustain():
    model, log = pluck()
    weights = np.sin(np.arange(1, 8) * np.pi / 8)
    bridge = model._state.bridge
    row = weights @ bridge.mesh.nodes[0][:, 1]
    takeup = np.r_[np.zeros(2400), np.linspace(0, .0006, 1440),
                   np.full(2400, .0006)]
    y = []
    errors = []
    for travel in takeup:
        before = bridge.q[0]
        block = model.render(model.position, [[travel]], [END])
        step = block.intervals[0]
        log.append(step)
        errors.append(abs(bridge.q[0] - before - DT*step.body_velocity[0]))
        y.append(row @ bridge.q)
    assert np.max(errors) < 1e-17
    first, last = pitch(y[:2400]), pitch(y[-2400:])
    assert first == pytest.approx(100., rel=.03)
    assert last / first == pytest.approx(np.sqrt(64.4 / 50.), rel=.02)
    assert np.mean(bridge.tension_n) == pytest.approx(64.4, rel=.01)
    assert sum(s.tuning_work_j for s in log) > .030
    balance(model, log)


def test_unresolved_step_leaves_state_unchanged():
    model = session()
    with pytest.raises(ValueError, match="crossing"):
        model.render(0, [[0.]], [END])
    with pytest.raises(ValueError, match="slack"):
        model.render(0, [[-.001]], [START])
    assert model._state.bridge.energy_j == 0.
    assert not model._state.bridge.v.any()


def test_boundary_sweep():
    inputs = []
    for depth in (.0004, .0008, .0012):
        start = START.copy()
        start[2] = PICK.radius_m - depth
        model = session(start=start)
        path = np.linspace(start, start + [0., .008, 0.], 193)
        log = model.render(0, np.zeros((192, 1)), path[1:]).intervals
        inputs.append(balance(model, log))
    assert 0 < inputs[0] < inputs[1] < inputs[2]

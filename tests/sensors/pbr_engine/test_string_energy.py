"""Independent port, storage and observation checks for string work."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
from test_string_archive import model
from test_string_bridge import BODY, PICK, START, WIRE
from test_string_session import DATA, DISTANCES, SOURCE, path


def test_silent_tuning_with_no_transverse_coupling():
    wire = replace(WIRE, bridge=[[0.], [6.], [3.]])
    stream = StringSession(
        BODY, [wire], PICK, START, exterior=DATA, sources=[SOURCE],
        outward_trace=[[1.]], distances_m=DISTANCES,
    )
    wind = np.linspace(0., 2e-5, 101)
    positions = np.r_[wind, wind[-2::-1]]
    tuning = []
    tension = [wire.preload_n]
    for index, travel in enumerate(positions[1:]):
        block = stream.render(index, [[travel]], [START])
        audit = block.audit()
        assert audit.balanced
        assert audit.contact_j == audit.radiated_j == 0
        assert not block.pressure_pa.any()
        tension.append(block.tension_n[0])
        tuning.append(audit.actuator_j)
        axial_storage(stream._state.bridge, wire, audit.closing_j)
    loads = np.asarray(tension)
    expected = np.diff(positions) * .5 * (loads[:-1] + loads[1:])
    np.testing.assert_allclose(tuning, expected, rtol=1e-13)
    assert min(tuning[:100]) > 0 > max(tuning[100:])


def axial_storage(bridge, wire, observed):
    h = wire.length_m / wire.spans
    interior = bridge.q[1:-1:3]
    x = np.r_[-bridge.q[-1], interior, 0.]
    extension = np.diff(x)
    elastic = wire.axial_rigidity_n * (extension @ extension) / (2 * h)
    kinetic = h * wire.kg_per_m * (bridge.v @ bridge.v) / 2
    preload = wire.preload_n * bridge.q[-1]
    assert observed == pytest.approx(elastic + kinetic + preload, abs=1e-17)


def test_audit_entry_exit_tuning_and_air():
    stream = model(StringSession)
    nuts, tips = path()
    full = stream.replay(0, nuts, tips)
    attack = stream.render(0, nuts[:96], tips[:96])
    assert attack.opening.cavity_j[0] > 0
    assert attack.audit().balanced
    tail = stream.render(96, nuts[96:], tips[96:])
    assert tail.audit().balanced
    assert tail.opening == attack.closing
    assert tail.closing == full.closing
    combined = np.vstack((attack.pressure_pa, tail.pressure_pa))
    np.testing.assert_array_equal(combined, full.pressure_pa)
    report = full.audit()
    assert report.balanced
    forces = np.stack([s.pick_force_n for s in full.intervals])
    work = np.sum(forces * np.diff(tips, axis=0, prepend=START[None]), 1)
    assert min(work) < 0 < max(work)
    assert work.sum() == pytest.approx(report.contact_j)
    assert not replace(report, actuator_j=0.).balanced
    duplicate = replace(report, radiated_j=2 * report.radiated_j)
    assert not duplicate.balanced
    assert not replace(report, dissipated_j=-report.dissipated_j).balanced

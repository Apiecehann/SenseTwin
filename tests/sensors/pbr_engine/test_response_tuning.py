"""Check the original tuning contract under each candidate explicitly."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
import test_string_energy as energy
import test_string_session as live
from test_string_session import session


@pytest.fixture(params=["A", "B"])
def policy(request):
    return request.param


def test_sustained_tuning(session, policy):
    live.test_sustained_tuning(session.enable_response(policy))


@pytest.fixture
def switched(monkeypatch, policy):
    def create(*args, **kwargs):
        return StringSession(*args, **kwargs).enable_response(policy)

    monkeypatch.setattr(energy, "StringSession", create)


def test_silent_tuning(switched):
    energy.test_silent_tuning_with_no_transverse_coupling()


def test_tuning_and_air(switched):
    energy.test_audit_entry_exit_tuning_and_air()


@pytest.mark.parametrize("spans", [6, 12, 16])
def test_tuning_resolution(policy, spans):
    wire = replace(live.WIRE, spans=spans)
    pick = replace(live.PICK, node=spans//2)
    stream = StringSession(
        live.BODY, [wire], pick, live.START, exterior=live.DATA,
        sources=[live.SOURCE], outward_trace=[[3.]],
        distances_m=live.DISTANCES,
    ).enable_response(policy, diagnostics=True)
    nuts, tips = live.path()
    whole = stream.replay(0, nuts, tips)
    assert whole.audit().balanced
    assert stream.render(0, nuts[:96], tips[:96]).audit().balanced
    tail = stream.render(96, nuts[96:], tips[96:])
    assert tail.audit().balanced
    assert tail.closing == whole.closing
    np.testing.assert_array_equal(
        whole.intervals.rows[96:], tail.intervals.rows,
    )


def test_tuning_threshold(session, policy):
    wire = live.WIRE
    length = wire.length_m/wire.spans
    limit = 1e-4 * wire.preload_n * length / wire.axial_rigidity_n
    steps = limit * np.array([.999, 1.001, -.999, -1.001])
    nuts = np.cumsum(steps)[:, None]
    tips = np.tile(live.START, (len(steps), 1))
    session.enable_response(policy, diagnostics=True)
    whole = session.replay(0, nuts, tips)
    assert whole.audit().balanced
    stats = whole.intervals.diagnostics
    refined = stats[:, 0] > stats[:, 8]
    np.testing.assert_array_equal(refined, abs(steps) > limit)
    for i, (nut, tip) in enumerate(zip(nuts, tips)):
        block = session.render(i, [nut], [tip])
        assert block.audit().balanced
        np.testing.assert_array_equal(
            block.intervals.rows[0], whole.intervals.rows[i],
        )

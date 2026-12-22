"""Native coupled groups with different meshes and a shared body."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core import native_numeric as ns
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    StringRecorder, restore,
)
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
from test_native_string import check_pressure, compare_replay, rows, stream
from test_string_archive import rewrite
from test_string_bridge import BODY, PICK, START, WIRE
from test_string_session import DISTANCES, SOURCE, path


def group(stream, wires, factory=StringSession):
    cavity = stream._state.bridge.loads[0]
    pick = replace(PICK, string=len(wires) - 1)
    import test_string_archive as fixture

    return factory(
        BODY, wires, pick, START, exterior=fixture.DATA, sources=[SOURCE],
        outward_trace=np.array([[3.]]), distances_m=DISTANCES[:1],
        cavities=[cavity],
    )


@pytest.mark.parametrize("version", [1, 2, 3])
def test_group_replay(stream, version):
    wires = [WIRE, WIRE]
    tips = path()[1][:300]
    nuts = np.linspace([0., 0.], [2e-6, -3e-6], len(tips))
    reference = group(stream, wires).render(0, nuts, tips)
    recorder = group(stream, wires, StringRecorder)
    live = recorder.render(0, nuts, tips)
    np.testing.assert_array_equal(rows(live), rows(reference))
    payload, digest = recorder.finish(len(tips))
    with np.load(BytesIO(payload)) as data:
        assert data["version"].item() == 4
        archive = rewrite(dict(data, version=np.array(version)))
    with pytest.raises(ValueError):
        restore(*archive, len(tips))
    session, drives, blade = restore(payload, digest, len(tips))
    compare_replay(session, reference, drives, blade)


def test_unequal_meshes(stream):
    wires = [replace(WIRE, spans=5, preload_n=38.),
             replace(WIRE, spans=6, axial_rigidity_n=9500.), WIRE]
    session = group(stream, wires)
    tips = path()[1][:400]
    nuts = np.linspace(np.zeros(3), [2e-6, -3e-6, 1e-6], len(tips))
    live = session.replay(0, nuts, tips)
    compare_replay(session.checkpoint(), live, nuts, tips)
    session.enable_response("full")
    reference = session.render(0, nuts, tips)
    assert live.audit().balanced
    np.testing.assert_allclose(rows(live), rows(reference),
                               rtol=1e-9, atol=1e-12)
    check_pressure(session, live)
    check_pressure(session, reference)
    np.testing.assert_allclose(live.tension_n, reference.tension_n)


def test_group_rejection(stream):
    session = group(stream, [WIRE] * 3)
    tips = path()[1][:30]
    nuts = np.zeros((len(tips), 3))
    with pytest.raises(ValueError, match="incomplete"):
        session.render(0, nuts[:, :2], tips)
    assert session.position == 0
    nuts[-1, 1] = -.001
    with pytest.raises(ValueError, match="slack"):
        session.render(0, nuts, tips)
    assert session.position == 0


@pytest.mark.parametrize("reason", ["scratch limit", "unsupported descriptor"])
def test_preflight_rejection(stream, monkeypatch, reason):
    session = group(stream, [WIRE] * 5)
    tips = path()[1][:8]
    nuts = np.zeros((len(tips), 5))
    expected = session.replay(0, nuts, tips)

    def reject(batch, jobs):
        raise ValueError(reason)

    with monkeypatch.context() as patch:
        patch.setattr(ns.NativeBatch, "run", reject)
        with pytest.raises(ValueError, match=reason):
            session.render(0, nuts, tips)
    assert session.position == 0
    actual = session.render(0, nuts, tips)
    np.testing.assert_array_equal(rows(actual), rows(expected))
    assert actual.closing == expected.closing

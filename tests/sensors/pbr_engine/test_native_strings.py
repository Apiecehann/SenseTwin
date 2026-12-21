"""Native coupled groups with different meshes and a shared body."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render import native_string as ns
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    StringRecorder, restore,
)
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
from test_native_string import compare_replay, rows, stream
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


def require_native(*args):
    pytest.fail("unexpected reference fallback")


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_group_reductions(stream, monkeypatch, version):
    wires = [WIRE, WIRE]
    tips = path()[1][:300]
    nuts = np.linspace([0., 0.], [2e-6, -3e-6], len(tips))
    with monkeypatch.context() as patch:
        patch.setattr(ns, "_batch", lambda: None)
        reference = group(stream, wires).render(0, nuts, tips)
    recorder = group(stream, wires, StringRecorder)
    live = recorder.render(0, nuts, tips)
    np.testing.assert_array_equal(rows(live), rows(reference))
    payload, _ = recorder.finish(len(tips))
    with np.load(BytesIO(payload)) as data:
        assert data["version"].item() == 2
        archive = rewrite(dict(data, version=np.array(version)))
    session, drives, blade = restore(*archive, len(tips))
    compare_replay(session, reference, drives, blade)


def test_unequal_meshes(stream, monkeypatch):
    wires = [replace(WIRE, spans=5, preload_n=38.),
             replace(WIRE, spans=6, axial_rigidity_n=9500.), WIRE]
    session = group(stream, wires)
    tips = path()[1][:400]
    nuts = np.linspace(np.zeros(3), [2e-6, -3e-6, 1e-6], len(tips))
    with monkeypatch.context() as patch:
        patch.setattr(type(session._state), "_reference", require_native)
        live = session.replay(0, nuts, tips)
        compare_replay(session.checkpoint(), live, nuts, tips)
    monkeypatch.setattr(ns, "_batch", lambda: None)
    reference = session.render(0, nuts, tips)
    assert live.audit().balanced
    np.testing.assert_allclose(rows(live), rows(reference),
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(live.pressure_pa, reference.pressure_pa,
                               rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(live.tension_n, reference.tension_n)


def test_group_rejection(stream):
    session = group(stream, [WIRE] * 3)
    tips = path()[1][:30]
    nuts = np.zeros((len(tips), 3))
    job, terminal, _ = ns._job(session._state.bridge, nuts, tips)
    terminal.fill(-1)
    job.data.strings.node = 22
    with pytest.raises(ValueError):
        ns._batch().run([job])
    np.testing.assert_array_equal(terminal, -1)
    nuts[-1, 1] = -.001
    with pytest.raises(ValueError, match="slack"):
        session.render(0, nuts, tips)
    assert session.position == 0


def test_preflight_fallback(stream, monkeypatch):
    session = group(stream, [WIRE] * 3)
    tips = path()[1][:8]
    nuts = np.zeros((len(tips), 3))
    batch = ns._batch()
    assert ns._supports_group(batch)
    original = batch.run

    def reject(jobs):
        raise ValueError("scratch limit")

    monkeypatch.setattr(batch, "run", reject)
    assert ns.run(session._state, nuts, tips) is None
    assert session.position == 0
    monkeypatch.setattr(batch, "run", original)
    assert ns.run(session._state, nuts, tips) is not None


def test_workspace_and_old_library(stream, monkeypatch):
    session = group(stream, [WIRE] * 5)
    assert not ns._supported(session._state)
    session = group(stream, [WIRE] * 3)

    def reject(jobs):
        raise ValueError("unsupported descriptor")

    batch = ns._batch()
    monkeypatch.setattr(batch, "run", reject)
    ns._supports_group.cache_clear()
    try:
        assert ns._available(batch, stream._state.bridge.mesh)
        assert not ns._available(batch, session._state.bridge.mesh)
    finally:
        ns._supports_group.cache_clear()

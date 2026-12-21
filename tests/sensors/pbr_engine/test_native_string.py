"""Coupled native string reference, block partition and rollback checks."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.render import native_string as ns
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    StringRecorder, restore,
)
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
from test_string_archive import model, rewrite
from test_string_session import DISTANCES, path


@pytest.fixture
def stream(monkeypatch):
    if ns._batch() is None:
        pytest.skip("build native string job")
    import test_string_archive as fixture

    distances = DISTANCES[:1]
    disk = piston(np.linspace(100, 1000, 16), .1 / np.sqrt(np.pi),
                  distances[:, 0])
    blade = replace(fixture.PICK, progressive_m=4e-5, damping_s_m=1.)
    monkeypatch.setattr(fixture, "DATA", disk)
    monkeypatch.setattr(fixture, "DISTANCES", distances)
    monkeypatch.setattr(fixture, "PICK", blade)
    session = model(StringSession)
    assert ns._supported(session._state)
    return session


def rows(block):
    return np.array([
        np.concatenate(tuple(vars(step).values()), axis=None)
        for step in block.intervals
    ])


def test_reference(stream, monkeypatch):
    nuts, tips = path()
    actual = stream.replay(0, nuts, tips)
    monkeypatch.setattr(ns, "_batch", lambda: None)
    expected = stream.render(0, nuts, tips)
    # FP64 triangular solves and modal reductions reassociate sums.
    np.testing.assert_allclose(rows(actual), rows(expected),
                               rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(actual.pressure_pa, expected.pressure_pa,
                               rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(actual.tension_n, expected.tension_n)
    for name, value in vars(actual.closing).items():
        np.testing.assert_allclose(value, getattr(expected.closing, name),
                                   rtol=1e-9, atol=1e-25)


def test_restart_and_rejection(stream):
    nuts, tips = path()
    expected = stream.replay(0, nuts, tips)
    first = stream.render(0, nuts[:113], tips[:113])
    bad = nuts[113:300].copy()
    bad[-1] = -.001
    with pytest.raises(ValueError, match="slack"):
        stream.render(113, bad, tips[113:300])
    assert stream.position == 113
    last = stream.render(113, nuts[113:], tips[113:])
    assert first.closing == last.opening
    assert expected.closing == last.closing
    np.testing.assert_array_equal(
        np.vstack((first.pressure_pa, last.pressure_pa)),
        expected.pressure_pa,
    )
    np.testing.assert_array_equal(
        np.vstack((rows(first), rows(last))), rows(expected),
    )


def test_factor_replay(stream, monkeypatch):
    nuts, tips = path()
    count = len(nuts)
    recorder = model(StringRecorder)
    live = recorder.render(0, nuts, tips)
    payload, digest = recorder.finish(count)
    current, _, _ = restore(payload, digest, count)
    with np.load(BytesIO(payload)) as data:
        assert data["version"].item() == 2
        original = dict(data, version=np.array(1))
    legacy, _, _ = restore(*rewrite(original), count)
    assert not current._state.legacy_factor
    assert legacy._state.legacy_factor
    compare_replay(current, live, nuts, tips)
    previous = legacy.replay(0, nuts, tips)
    np.testing.assert_allclose(rows(live), rows(previous), atol=1e-12)
    np.testing.assert_allclose(live.pressure_pa, previous.pressure_pa,
                               atol=1e-14)
    np.testing.assert_allclose(live.tension_n, previous.tension_n)
    monkeypatch.setattr(ns, "_factor", original_factor)
    compare_replay(stream, previous, nuts, tips)


def original_factor(matrix, legacy):
    return np.linalg.cholesky(matrix)


def compare_replay(stream, expected, nuts, tips):
    first = stream.render(0, nuts[:173], tips[:173])
    last = stream.render(173, nuts[173:], tips[173:])
    np.testing.assert_array_equal(
        np.vstack((rows(first), rows(last))), rows(expected),
    )
    np.testing.assert_array_equal(
        np.vstack((first.pressure_pa, last.pressure_pa)),
        expected.pressure_pa,
    )
    assert last.closing == expected.closing


def test_independent_jobs_atomic(stream):
    nuts, tips = path()
    batch = ns._batch()
    b = stream._state.bridge
    one, x, a = ns._job(b, nuts, tips)
    two, y, c = ns._job(b, nuts, tips)
    batch.run([one, two])
    np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(a, c)
    x.fill(-1)
    c.fill(-1)
    two.data.string.input[0] = np.nan
    with pytest.raises(RuntimeError):
        batch.run([one, two])
    np.testing.assert_array_equal(x, -1)
    np.testing.assert_array_equal(c, -1)
    two.data.string.inputs -= 1
    with pytest.raises(ValueError):
        batch.run([one, two])

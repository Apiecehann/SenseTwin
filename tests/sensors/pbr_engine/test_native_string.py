"""Coupled native string reference, block partition and rollback checks."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.exterior import piston
from sensetwin.sensors.audio.pbr_engine.core import native_numeric as ns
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
    import test_string_archive as fixture

    distances = DISTANCES[:1]
    disk = piston(np.linspace(100, 1000, 16), .1 / np.sqrt(np.pi),
                  distances[:, 0])
    blade = replace(fixture.PICK, progressive_m=4e-5, damping_s_m=1.)
    monkeypatch.setattr(fixture, "DATA", disk)
    monkeypatch.setattr(fixture, "DISTANCES", distances)
    monkeypatch.setattr(fixture, "PICK", blade)
    return model(StringSession)


def rows(block):
    return np.array([
        np.concatenate(tuple(vars(step).values()), axis=None)
        for step in block.intervals
    ])


def check_pressure(stream, result):
    field = stream.checkpoint()._state.field
    speeds = result.intervals.rows[:, -1]
    expected = [field.advance([speed]) for speed in speeds]
    np.testing.assert_array_equal(result.pressure_pa, expected)


def test_reference(stream):
    nuts, tips = path()
    actual = stream.replay(0, nuts, tips)
    stream.enable_response("full")
    expected = stream.render(0, nuts, tips)
    # Compare port elimination against full propagation.
    np.testing.assert_allclose(rows(actual), rows(expected),
                               rtol=1e-9, atol=1e-12)
    check_pressure(stream, actual)
    check_pressure(stream, expected)
    np.testing.assert_allclose(actual.tension_n, expected.tension_n)
    for name, value in vars(actual.closing).items():
        np.testing.assert_allclose(value, getattr(expected.closing, name),
                                   rtol=1e-9, atol=1e-25)


def test_old_checkpoint(stream):
    stream.enable_response("B")
    del stream._locked
    with pytest.raises(ValueError, match="unsupported string checkpoint"):
        stream.render(0, *path())
    with pytest.raises(ValueError, match="unsupported string checkpoint"):
        stream.checkpoint()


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


@pytest.mark.parametrize("version", [1, 2, 3])
def test_archive_replay(stream, version):
    nuts, tips = path()
    count = len(nuts)
    recorder = model(StringRecorder)
    live = recorder.render(0, nuts, tips)
    payload, digest = recorder.finish(count)
    current, _, _ = restore(payload, digest, count)
    with np.load(BytesIO(payload)) as data:
        assert data["version"].item() == 4
        original = dict(data, version=np.array(version))
    with pytest.raises(ValueError):
        restore(*rewrite(original), count)
    with pytest.raises(ValueError):
        current.enable_response("B")
    compare_replay(current, live, nuts, tips)
    compare_replay(stream, live, nuts, tips)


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


def test_independent_jobs_atomic(stream, monkeypatch):
    stream.enable_response()
    jobs = []
    batches = []
    run = ns.NativeBatch.run

    def capture(batch, items):
        batches.append(batch)
        jobs.extend(items)
        return run(batch, items)

    with monkeypatch.context() as patch:
        patch.setattr(ns.NativeBatch, "run", capture)
        stream.replay(0, *path())
        stream.replay(0, *path())
    one, two = jobs
    batch = batches[0]
    batch.run(jobs)
    x, y = (np.ctypeslib.as_array(j.output, (j.n_output,))
            for j in (one.data.numeric, two.data.numeric))
    np.testing.assert_array_equal(x, y)
    x.fill(-1)
    y.fill(-1)
    two.data.numeric.input[0] = np.nan
    with pytest.raises((ValueError, RuntimeError)):
        batch.run(jobs)
    np.testing.assert_array_equal(x, -1)
    np.testing.assert_array_equal(y, -1)
    two.data.numeric.n_input -= 1
    with pytest.raises(ValueError):
        batch.run(jobs)

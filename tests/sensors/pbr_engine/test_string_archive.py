"""Raw input fidelity, episode completeness and detached integrity."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics.cavity_modes import (
    CavityState, Rectangle, box_modes,
)
from sensetwin.sensors.audio.pbr_engine.physics.string_bridge import Load
from sensetwin.sensors.audio.pbr_engine.render.string_archive import (
    StringRecorder, restore,
)
from sensetwin.sensors.audio.pbr_engine.render.string_session import (
    StringSession,
)
from test_string_bridge import BODY, PICK, START, WIRE
from test_string_session import DATA, DISTANCES, SOURCE, path


def model(factory):
    patch = Rectangle("wall", (0, 0, 0), (0, .1, .1))
    state = CavityState(box_modes((.4, .3, .2), 600, [patch]))
    state.advance([.0001], 1 / 48000)
    trace = np.array([[3.]])
    session = factory(
        BODY, [WIRE], PICK, START, exterior=DATA, sources=[SOURCE],
        outward_trace=trace, distances_m=DISTANCES,
        cavities=[Load(state, -trace)],
    )
    state.advance([.1], 1 / 48000)
    trace[:] = 0
    return session


def test_different_segmentation():
    live = model(StringRecorder)
    nuts, tips = path()
    n = len(nuts)
    expected = model(StringSession).render(0, nuts, tips)
    first = live.render(0, nuts[:96], tips[:96])
    with pytest.raises(ValueError, match="consecutive"):
        live.render(99, nuts[96:], tips[96:])
    with pytest.raises(ValueError, match="incomplete"):
        live.finish(n)
    last = live.render(96, nuts[96:], tips[96:])
    pressure = np.vstack((first.pressure_pa, last.pressure_pa))
    np.testing.assert_array_equal(expected.pressure_pa, pressure)
    nuts[:] = tips[:] = 0
    restored, takeup, pick = restore(*live.finish(n), n)
    original = path()
    np.testing.assert_array_equal(takeup, original[0])
    np.testing.assert_array_equal(pick, original[1])
    a = restored.render(0, takeup[:300], pick[:300])
    b = restored.render(300, takeup[300:], pick[300:])
    assert first.opening.cavity_j[0] > 0
    assert first.opening == a.opening
    assert last.closing == b.closing == expected.closing
    np.testing.assert_array_equal(pressure, np.vstack((
        a.pressure_pa, b.pressure_pa,
    )))
    compare(first.intervals + last.intervals, a.intervals + b.intervals)


def compare(live, replay):
    for x, y in zip(live, replay, strict=True):
        assert x.acoustic_work_j == y.acoustic_work_j
        assert x.pick_work_j == y.pick_work_j
        assert x.tuning_work_j == y.tuning_work_j
        assert x.damping_j == y.damping_j
        assert x.sliding_j == y.sliding_j


@pytest.fixture(scope="module")
def archive():
    recorder = model(StringRecorder)
    nuts, tips = path()
    recorder.render(0, nuts[:3], tips[:3])
    return recorder.finish(3)


def test_invalid_episode(archive):
    payload, digest = archive
    with pytest.raises(ValueError, match="checksum"):
        restore(payload[:-1], digest, 3)
    with pytest.raises(ValueError, match="incomplete"):
        restore(payload, digest, 4)


def rewrite(data):
    stream = BytesIO()
    np.savez(stream, **data)
    payload = stream.getvalue()
    return payload, sha256(payload).hexdigest()


def test_legacy_linear_pick(archive):
    with np.load(BytesIO(archive[0]), allow_pickle=False) as raw:
        data = dict(raw)
    del data["pick.progressive_m"], data["pick.damping_s_m"]
    legacy, nuts, tips = restore(*rewrite(data), 3)
    current, _, _ = restore(*archive, 3)
    assert legacy.render(0, nuts, tips).closing == current.render(
        0, nuts, tips
    ).closing


@pytest.mark.parametrize("key", [
    "string.0.bridge", "cavity.0.coordinates", "loss.0.reference",
    "exterior.pressure_transfer", "tip_m", "takeup_m", "tips_m",
])
def test_missing(archive, key):
    with np.load(BytesIO(archive[0]), allow_pickle=False) as raw:
        data = dict(raw)
    del data[key]
    with pytest.raises(ValueError):
        restore(*rewrite(data), 3)


@pytest.mark.parametrize(("key", "value"), [
    ("sample", [0, 2, 1]), ("version", 0), ("extra", 0),
    ("tips_m", np.zeros((3, 3), np.float32)),
    ("takeup_m", np.zeros((2, 1))), ("tip_m", np.array([None])),
    ("loss.0.includes_exterior", True),
    ("pick.node", 4.0), ("tip_m", ["0", "-.004", ".001"]),
])
def test_invalid_evidence(archive, key, value):
    with np.load(BytesIO(archive[0]), allow_pickle=False) as raw:
        data = dict(raw)
    data[key] = value
    with pytest.raises(ValueError):
        restore(*rewrite(data), 3)

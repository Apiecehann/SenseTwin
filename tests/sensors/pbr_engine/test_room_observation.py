"""Intermittent room readout against continuously propagated pressure."""
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.polar import Measured
from sensetwin.sensors.audio.pbr_engine.physics.room_batch import CpuPaths
from sensetwin.sensors.audio.pbr_engine.physics.room_paths import Arrival
from sensetwin.sensors.audio.pbr_engine.physics.room_stream import RoomStream
from test_room_paths import BACK, MIC, PULSE, SOURCE, _panel


def test_late_observer():
    calls = []

    def solve(batch):
        calls.append(batch.panels)
        return CpuPaths()(batch)

    polar = Measured([SOURCE, (-1, 0, 0)], [[1., .5], [-1., .2]])
    live = RoomStream(MIC.position, polar=polar, air_db_m=2.)
    lazy = RoomStream(MIC.position, polar=polar, air_db_m=2.,
                      solver=solve).observe(700)
    expected = []
    for i, pose in enumerate([MIC, BACK, MIC, BACK]):
        x = PULSE[:180].copy()
        scene = [_panel(-1)] if i == 0 else []
        src = np.array(SOURCE) * (1 + .1 * i)
        expected.append(live.process(x, src, pose, scene))
        end = lazy.advance(x, src, pose, scene)
        scene.clear()
        src[:] = 0.
        x[:] = 0.
    assert calls == []
    pressure = np.concatenate(expected)
    part = lazy.read(200, 359)
    np.testing.assert_array_equal(part, pressure[200:359])
    part[:] = 0.
    assert calls == [(_panel(-1),), ()]
    np.testing.assert_array_equal(lazy.read(20, end), pressure[20:])
    np.testing.assert_array_equal(lazy.read(200, 359), pressure[200:359])
    assert len(calls) == 4
    with pytest.raises(ValueError, match="history"):
        lazy.read(19, end)
    with pytest.raises(ValueError, match="history"):
        lazy.read(end, end + 1)


def _silence(lazy, count):
    while count:
        n = min(4096, count)
        lazy.advance(np.zeros(n), SOURCE, MIC)
        count -= n


def test_last_possible_sample_and_gap():
    calls = []

    def solve(batch):
        calls.append(batch)
        path = Arrival(np.array(SOURCE), 2 * C_AIR, np.ones(140))
        return {(0, 0): [path]}

    polar = Measured([SOURCE], [[0., 0., 1.]])
    stream = RoomStream(MIC.position, solver=solve, air_db_m=2.,
                        polar=polar)
    lazy = stream.observe(1, max_kernel_samples=140)
    tail = 2 * SR + 140 + 2
    lazy.advance([1.], SOURCE, MIC, [_panel(-1)])
    _silence(lazy, tail)
    assert lazy.read(tail, tail + 1)[0] == .5
    lazy.advance([1.], SOURCE, MIC, [_panel(-1)])
    _silence(lazy, tail + 1)
    last = 2 * tail + 2
    assert lazy.read(last, last + 1)[0] == 0.
    assert len(calls) == 1


def test_retry_preserves_committed_waves():
    calls = []

    def solve(batch):
        calls.append(batch)
        if len(calls) == 3:
            bad = Arrival(np.array(SOURCE), 1., np.ones(131))
            return {(0, 0): [bad]}
        return CpuPaths()(batch)

    live = RoomStream(MIC.position)
    lazy = RoomStream(MIC.position, solver=solve).observe(900)
    expected = []
    for scene in [(), (), (_panel(-1),)]:
        expected.append(live.process(PULSE[:180], SOURCE, MIC, scene))
        lazy.advance(PULSE[:180], SOURCE, MIC, scene)
    lazy.read(0, 10)
    with pytest.raises(ValueError, match="kernel"):
        lazy.read(0, 540)
    with pytest.raises(ValueError, match="moving mic"):
        lazy.advance([1.], SOURCE, type(MIC)(position=SOURCE))
    np.testing.assert_array_equal(lazy.read(0, 540), np.hstack(expected))
    assert len(calls) == 5

"""Independent replacements for visibility and whole room solves."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.polar import FirstOrder
from sensetwin.sensors.audio.pbr_engine.physics.room_batch import (
    CpuPaths, RoomBatch,
)
from sensetwin.sensors.audio.pbr_engine.physics.room_geometry import (
    cpu_hits,
)
from sensetwin.sensors.audio.pbr_engine.physics.room_paths import (
    Arrival, FULL,
)
from sensetwin.sensors.audio.pbr_engine.physics.room_stream import (
    RoomStream,
)
from test_room_paths import BACK, MIC, PULSE, SILENCE, SOURCE, _panel


def _free(batch):
    groups = {}
    for i, j in batch.pairs():
        delta = batch.sources[i] - batch.receivers[j]
        length = np.linalg.norm(delta)
        groups[i, j] = [Arrival(delta / length, length, FULL / length)]
    return groups


def test_multiple_pairs():
    sources = np.array([SOURCE, (2., .5, 1.)])
    batch = RoomBatch(sources, [MIC.position, (0., 1., 0.)])
    sources[:] = 0
    expected = batch.solve(CpuPaths())
    actual = batch.solve(_free)
    assert len(actual) == 4
    for key, paths in actual.items():
        a, = paths
        b, = expected[key]
        np.testing.assert_array_equal(a.direction, b.direction)
        np.testing.assert_array_equal(a.taps, b.taps)
        assert a.length == b.length


def _render(scene, **options):
    stream = RoomStream(MIC.position, air_db_m=2., polar=FirstOrder(.2),
                        **options)
    early = stream.process(PULSE[:35], SOURCE, MIC, scene)
    late = stream.process(SILENCE[35:], SOURCE, BACK)
    return np.r_[early, late]


@pytest.mark.parametrize("scene", [(), (_panel(.5),), (_panel(-1),)])
def test_replacements(scene):
    calls = []

    def query(panels, starts, ends):
        calls.append(len(starts))
        return cpu_hits(panels, starts, ends)

    reference = _render(scene)
    np.testing.assert_array_equal(_render(scene, query=query), reference)
    assert calls
    batch = RoomBatch([SOURCE], [MIC.position], scene)
    paths = list(batch.solve(CpuPaths())[0, 0])
    calls.clear()

    def replay(request):
        calls.append(request.panels)
        return {(0, 0): paths}

    np.testing.assert_array_equal(_render(scene, solver=replay), reference)
    assert calls == [scene]


def test_free_partition():
    stream = RoomStream(MIC.position, solver=_free)
    x = np.random.default_rng(3).normal(size=1024)
    expected = RoomStream(MIC.position).process(x, SOURCE, MIC)
    parts = [stream.process(block, SOURCE, MIC)
             for block in np.split(x, [13, 50, 120, 390])]
    np.testing.assert_allclose(np.concatenate(parts), expected, atol=1e-12)


_GOOD = Arrival(np.array(SOURCE), 1., FULL)


@pytest.mark.parametrize("groups", [
    {}, {(1, 0): [_GOOD]}, {(0, 0): []}, {(0, 0): [_GOOD, _GOOD]},
    {(0, 0): [replace(_GOOD, direction=[2, 0, 0])]},
    {(0, 0): [replace(_GOOD, taps=[np.nan])]},
    {(0, 0): [replace(_GOOD, taps=-FULL)]},
    {(0, 0): [replace(_GOOD, length=-1)]},
    {(0, 0): [replace(_GOOD, length=np.inf)]},
])
def test_rejected_block_keeps_pending(groups):
    results = iter([{(0, 0): [_GOOD]}, groups])
    stream = RoomStream(MIC.position, solver=lambda _: next(results))
    start = stream.process(PULSE[:20], SOURCE, MIC)
    with pytest.raises(ValueError):
        stream.process(PULSE, SOURCE, MIC)
    tail = stream.process(SILENCE[20:], SOURCE, MIC)
    expected = RoomStream(MIC.position).process(PULSE, SOURCE, MIC)
    np.testing.assert_array_equal(np.r_[start, tail], expected)


def test_invalid_visibility():
    stream = RoomStream(MIC.position, query=lambda *_: np.array([0]))
    with pytest.raises(ValueError, match="invalid panel"):
        stream.process(PULSE, SOURCE, MIC)

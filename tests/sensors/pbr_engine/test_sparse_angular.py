"""Shared angular work across disjoint intervals of modal excitation."""
import tracemalloc
from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import angular_budget as budget


def _loads(starts, levels):
    bank = SimpleNamespace(frequency_hz=np.linspace(100., 2000., 16),
                           mass_kg=np.linspace(.5, 2., 16),
                           rt60_s=np.full(16, 2.))
    items = []
    for i, (start, level) in enumerate(zip(starts, levels)):
        source = SimpleNamespace(source_id=i, segment_id=0)
        part = SimpleNamespace(bank=bank, start=start, owner="plate",
                               identity=None, members=(),
                               drive=np.full((16, 8), level))
        items.append(SimpleNamespace(source=source, banks=(part,),
                                     power_w=np.zeros(8)))
    return items


def test_sparse_signed_prefixes(monkeypatch):
    starts = [98, 0, 3, 98, 140]
    items = _loads(starts, [1., 2., -.25, -1., .1])
    dense = np.zeros((len(items), 16, 148))
    for row, item, start in zip(dense, items, starts):
        row[:, start:start + 8] = item.banks[0].drive
    combined = dense.sum(axis=0)
    bank = items[0].banks[0].bank
    expected = [budget.signed_work(bank, combined, row) for row in dense]
    assert np.any(expected[0])
    np.testing.assert_array_equal(expected[0], -expected[3])
    calls = []
    advance = budget._advance

    def record(steps, state, gap, drive):
        calls.append(drive.shape[1])
        return advance(steps, state, gap, drive)

    monkeypatch.setattr(budget, "_advance", record)
    tracks = budget._trajectories(items)
    for item, start, work in zip(items, starts, expected):
        result = budget._work(item, tracks)
        np.testing.assert_allclose(result, work[start:start + 8],
                                   rtol=1e-10, atol=1e-19)
    assert calls == [11, 8, 8]


def _peak(gap):
    items = _loads([0, 8 + gap], [1., -1.])
    tracemalloc.start()
    try:
        budget.shared_work(items)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_gap_memory():
    budget.shared_work(_loads([0, 10], [1., -1.]))
    baseline = _peak(0)
    assert _peak(480_000) < baseline + 1024**2

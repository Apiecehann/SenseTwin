"""Operation-bounded authored/automatic contact matching regressions."""
from __future__ import annotations

import pytest

from sensetwin.sensors.audio import automatic_contact_apply as apply
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord


def _holds(count, *, normal=(0.0, 0.0, -1.0), source="automatic"):
    return tuple(ContactRecord.sustained(
        1.0, 1.0, 10.0, port_a="A.p", port_b="B.p", normal=normal,
        source=source) for _index in range(count))


def _diagnostics():
    return {"authored_duplicates": [], "telemetry_replaced": 0}


def test_thousand_by_thousand_overlap_removes_each_record_once(monkeypatch):
    instances = []
    original_index = apply.ContactMatchIndex
    original_decision = apply._duplicate
    calls = []

    class Indexed(original_index):
        def __init__(self, records):
            super().__init__(records)
            instances.append(self)

    def decision(first, second):
        calls.append((first.time_s, second.time_s))
        return original_decision(first, second)

    monkeypatch.setattr(apply, "ContactMatchIndex", Indexed)
    monkeypatch.setattr(apply, "_duplicate", decision)
    result = apply._authored_holds(
        _holds(1000, source="authored"), _holds(1000), _diagnostics())
    assert len(result) == 1000
    assert len(calls) == 1000
    assert instances[0].query_steps < 50000


def test_thousand_by_thousand_conflict_fails_after_index_lookup(monkeypatch):
    instances = []
    original_index = apply.ContactMatchIndex

    class Indexed(original_index):
        def __init__(self, records):
            super().__init__(records)
            instances.append(self)

    monkeypatch.setattr(apply, "ContactMatchIndex", Indexed)
    with pytest.raises(ValueError, match="conflict"):
        apply._authored_holds(
            _holds(1000, normal=(0.0, 0.0, 1.0), source="authored"),
            _holds(1000), _diagnostics())
    assert instances[0].query_steps < 1000


def test_normal_tolerance_uses_neighbor_buckets():
    normal = (1.0e-7, 0.0, -(1.0 - 0.5e-14) ** 0.5)
    result = apply._authored_holds(
        _holds(1, normal=normal, source="authored"), _holds(1),
        _diagnostics())
    assert len(result) == 1
    assert result[0].source == "authored"

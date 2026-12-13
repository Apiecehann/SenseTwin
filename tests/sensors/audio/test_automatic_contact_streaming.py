"""Constant-time automatic-contact history and strict spool finalization."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from sensetwin.runtime.telemetry import ChunkSpool, Record
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)


@dataclass(frozen=True)
class Batch:
    shape_labels: tuple = ("a", "ground")
    body_labels: tuple = ("body",)
    time_s: float = 0.02


class Recorder:
    def __init__(self):
        self.time = 0.0

    def read(self, manager, time_s, duration_s):
        self.time = time_s
        return Batch(time_s=time_s)

    def reset(self):
        self.time = 0.0

    def close(self):
        return None


class Spool:
    def __init__(self):
        self.records = []
        self.closed = 0

    def append(self, record):
        self.records.append(record)

    def close(self):
        self.closed += 1


def _cfg():
    return SimpleNamespace(
        shape_members={"a": "A"}, body_members={"body": "A"},
        external_shapes=("ground",), ignored_shapes=(),
        external_radii_m={"ground": 0.5}, body_to_member={"A": {}},
    )


def _record(name, fields, *, seq):
    return Record("event", name, seq=seq, fields=tuple(fields.items()))


def test_streaming_batches_are_not_retained_and_close_on_reset(tmp_path):
    spool = ChunkSpool(tmp_path / "contacts", chunk_size=17)
    runtime = AutomaticContactRuntime(
        _cfg(), Recorder(), spool_factory=lambda: spool,
        record_factory=_record)
    for step in range(1, 101):
        runtime.capture(None, step / 30, 1 / 30)
    assert runtime.batches == ()
    assert spool.record_count == 100
    runtime.capture(None, 100 / 30, 1 / 30)
    assert spool.record_count == 100
    runtime.reset()
    assert (tmp_path / "contacts" / "manifest.jsonl").is_file()
    runtime.close()


def test_batches_property_is_an_immutable_boundary_snapshot():
    runtime = AutomaticContactRuntime(_cfg(), Recorder())
    first = runtime.capture(None, 0.02, 0.02)
    snapshot = runtime.batches
    runtime.capture(None, 0.04, 0.02)
    assert snapshot == (first,)
    assert isinstance(snapshot, tuple)
    runtime.close()
    assert runtime.batches == ()

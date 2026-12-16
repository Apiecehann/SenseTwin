"""Constant-memory automatic-contact capture and bounded window tests."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from sensetwin.runtime.telemetry import (
    BinaryChunkSpool, Record, iter_spool_records,
)
from sensetwin.sensors.audio.automatic_contact_motion import (
    build_motion_record, build_state_motion_record,
)
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from sensetwin.sensors.audio.automatic_contact_stream import (
    ContactBatchReader, WindowReader,
)


@dataclass(frozen=True)
class Batch:
    sample_index: int = 0
    capture_sequence: int = 0
    time_s: float = 0.02
    duration_s: float = 0.02
    contacts: tuple = ()
    contact_body_poses: tuple = ()
    event_body_poses: tuple = ()
    shape_labels: tuple = ("a", "ground")
    body_labels: tuple = ("body",)
    shape_body: tuple = (0, -1)
    shape_world: tuple = (0, -1)
    body_world: tuple = (0,)
    pair_summaries: tuple = ()
    pair_impact_runs: tuple = ()
    member_motion: object = None
    dropped_samples: int = 0


class Recorder:
    def __init__(self):
        self.time = 0.0
        self.count = 0

    def read(self, manager, time_s, duration_s):
        self.time = time_s
        self.count += 1
        return Batch(self.count, self.count, time_s, duration_s)

    def reset(self):
        self.time = 0.0
        self.count = 0

    def close(self):
        return None


def _cfg():
    return SimpleNamespace(
        shape_members={"a": "A"}, body_members={"body": "A"},
        external_shapes=("ground",), ignored_shapes=(),
        external_radii_m={"ground": 0.5}, body_to_member={"A": {}},
    )


def _manager():
    import numpy as np

    return SimpleNamespace(get_state_0=lambda: SimpleNamespace(
        body_q=np.zeros((1, 7)), body_qd=np.zeros((1, 6))))


def _record(name, fields, *, seq):
    return Record("event", name, seq=seq, fields=tuple(fields.items()))


class _Spool:
    def __init__(self):
        self.records = []

    def append(self, record):
        self.records.append(record)

    def close(self):
        pass


def test_spooled_capture_requires_explicit_record_factory():
    with pytest.raises(ValueError, match="explicit record factory"):
        AutomaticContactRuntime(
            _cfg(), Recorder(), spool_factory=lambda: _Spool())


def test_explicit_record_factory_streams_sequential_neutral_records():
    spool = _Spool()
    runtime = AutomaticContactRuntime(
        _cfg(), Recorder(), spool_factory=lambda: spool,
        record_factory=_record)
    runtime.capture(_manager(), 0.02, 0.02)
    runtime.capture(_manager(), 0.04, 0.02)
    assert [(record.kind, record.name, record.seq) for record in spool.records
            ] == [("event", "automatic_contact.batch", 0),
                 ("event", "automatic_contact.batch", 1)]
    assert dict(spool.records[1].fields)["time_s"] == 0.04
    assert runtime.batches == ()
    runtime.close()


def test_explicit_record_factory_controls_spooled_records():
    spool = _Spool()
    calls = []
    explicit = _record(
        "automatic_contact.batch", {"source": "explicit"}, seq=0)

    def record(name, fields, *, seq):
        calls.append((name, seq))
        return explicit

    runtime = AutomaticContactRuntime(
        _cfg(), Recorder(), spool_factory=lambda: spool,
        record_factory=record)
    runtime.capture(_manager(), 0.02, 0.02)
    assert calls == [("automatic_contact.batch", 0)]
    assert spool.records == [explicit]
    runtime.close()


def test_streaming_batches_are_not_retained_and_close_on_reset(tmp_path):
    spool = BinaryChunkSpool(tmp_path / "contacts", chunk_size=17)
    runtime = AutomaticContactRuntime(
        _cfg(), Recorder(), spool_factory=lambda: spool,
        record_factory=_record)
    manager = _manager()
    for step in range(1, 101):
        runtime.capture(manager, step / 30, 1 / 30)
    assert runtime.batches == ()
    assert spool.record_count == 100
    runtime.capture(None, 100 / 30, 1 / 30)
    assert spool.record_count == 100
    runtime.reset()
    assert (tmp_path / "contacts" / "manifest.jsonl").is_file()
    runtime.close()


def test_attached_spool_uses_injected_record_factory(tmp_path):
    import numpy as np

    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    from tests.sensors.audio.test_automatic_contact_io import cfg

    settings = cfg()

    def read(manager, time, duration):
        return Batch(
            int(time * 100), int(time * 100), time, duration,
            shape_labels=tuple(settings.shape_members),
            body_labels=tuple(settings.body_members),
            shape_body=(0, 1), shape_world=(0, 0), body_world=(0, 0))

    recorder = SimpleNamespace(read=read, reset=lambda: None,
                               close=lambda: None)
    spool = BinaryChunkSpool(tmp_path / "attached.spool", chunk_size=1)
    runtime = AutomaticContactRuntime(settings, recorder)
    runtime.attach_spool_factory(
        lambda: spool, record_reader=iter_spool_records,
        record_factory=lambda name, fields, *, seq: Record(
            "event", name, seq=seq, fields=tuple(fields.items())))
    count = len(settings.body_members)
    poses = np.zeros((count, 7))
    poses[:, 3] = 1.0
    manager = SimpleNamespace(get_state_0=lambda: SimpleNamespace(
        body_q=poses, body_qd=np.zeros((count, 6))))
    runtime.capture(manager, 0.01, 0.01)
    path = tmp_path / "attached.npz"
    runtime.save(path)
    reader = open_automatic_contacts(path)
    assert next(reader.iter_batches()).sample_index == 1
    runtime.close()


def test_non_spool_runtime_retains_only_latest_batch():
    runtime = AutomaticContactRuntime(_cfg(), Recorder())
    manager = _manager()
    first = runtime.capture(manager, 0.02, 0.02)
    assert runtime.batches == (first,)
    second = runtime.capture(manager, 0.04, 0.02)
    assert runtime.batches == (second,)
    runtime.reset()
    assert runtime.batches == ()
    runtime.close()


def test_motion_states_distinguish_constant_velocity_from_acceleration():
    current = {"A": {"v_m_s": (1, 0, 0), "omega_rad_s": (0, 0, 0)}}
    constant = build_state_motion_record(current, current, 0.02)
    assert constant.members[0].max_delta_v_m_s == 0
    previous = {"A": {"v_m_s": (0, 0, 0), "omega_rad_s": (0, 0, 0)}}
    accelerated = build_state_motion_record(current, previous, 0.02)
    assert accelerated.members[0].max_delta_v_m_s == 1


def test_motion_pose_three_samples_distinguish_constant_velocity():
    poses = [{"A": {"position_m": (value, 0, 0),
                    "quaternion_xyzw": (0, 0, 0, 1)}}
             for value in (0, 1, 2)]
    record = build_motion_record(poses[2], poses[1], 1.0, older=poses[0])
    assert record.members[0].start_v_m_s == (1, 0, 0)
    assert record.members[0].end_v_m_s == (1, 0, 0)
    assert record.members[0].max_delta_v_m_s == 0


def test_runtime_uses_true_body_state_endpoint_velocities():
    import numpy as np

    pose = SimpleNamespace(body_id=0, world=0,
                           position_world_m=(0, 0, 0),
                           quaternion_world_xyzw=(0, 0, 0, 1))

    class StateRecorder(Recorder):
        def read(self, manager, time_s, duration_s):
            self.count += 1
            return Batch(self.count, self.count, time_s, duration_s,
                         event_body_poses=(pose,))

    class Manager:
        def get_state_0(self):
            return SimpleNamespace(
                body_q=np.zeros((1, 7)), body_qd=np.array(
                    [[1, 0, 0, 0, 0, 1]], dtype=float))

    runtime = AutomaticContactRuntime(_cfg(), StateRecorder())
    first = runtime.capture(Manager(), 0.01, 0.01)
    second = runtime.capture(Manager(), 0.02, 0.01)
    assert first.member_motion.source == "simulator_body_state"
    assert second.member_motion.members[0].start_v_m_s == (1, 0, 0)
    assert second.member_motion.members[0].end_v_m_s == (1, 0, 0)
    assert second.member_motion.members[0].start_omega_rad_s == (0, 0, 1)
    assert second.member_motion.members[0].max_delta_v_m_s == 0
    runtime.close()


def test_window_size_is_bounded_and_half_open():
    batches = [Batch(index, index, index * 0.1, 0.1)
               for index in range(1000)]
    source = ContactBatchReader(lambda: iter(batches))
    reader = WindowReader(source, core_s=1.0,
                          pre_roll_s=0.2, tail_s=0.2, max_batches=16)
    windows = list(reader.iter_windows())
    assert all(len(window.batches) <= 16 for window in windows)
    assert windows[0].batches[0].sample_index == 0
    assert windows[0].stop_sample == 10
    assert windows[0].tail_stop_sample == 12
    assert all(isinstance(window.chunk_index, int)
               for window in windows)
    assert windows[0].chunk_index == windows[0].start_sample


def test_window_capacity_excess_is_refused():
    batches = [Batch(index, index, index * 0.1, 0.1)
               for index in range(20)]
    source = ContactBatchReader(lambda: iter(batches))
    reader = WindowReader(source, max_batches=4)
    with pytest.raises(ValueError, match="capacity"):
        list(reader.iter_windows())


def test_large_pre_roll_keeps_each_core_window_populated():
    batches = [Batch(index, index, index * 0.1, 0.1)
               for index in range(100)]
    source = ContactBatchReader(lambda: iter(batches))
    reader = WindowReader(source, core_s=1.0, pre_roll_s=2.0,
                          tail_s=4.0, max_batches=512)
    windows = tuple(reader.iter_windows())
    assert len(windows) >= 2
    for window in windows:
        core = tuple(batch for batch in window.batches
                     if window.start_sample <= batch.sample_index
                     < window.stop_sample)
        assert core

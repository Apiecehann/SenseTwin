"""Version-6 bounded roundtrip, replay and framed-spool recovery tests."""
from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from queue import Full
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.runtime.telemetry import (
    BinaryChunkSpool, ChunkSpool, Record, iter_spool_records,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts, save_automatic_contacts,
)
from tests.sensors.audio.test_automatic_contact_v4_io import _read, _rewrite
from sensetwin.sensors.audio.automatic_contact_motion import (
    build_state_motion_record,
)
from sensetwin.sensors.audio.automatic_contact_queue import BoundedRecordQueue
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from tests.sensors.audio.automatic_contact_fixtures import batch, contact
from tests.sensors.audio.test_automatic_contact_io import cfg
from tests.sensors.audio.test_automatic_contact_v4_io import _capture, _impact
from tests.sensors.audio.test_automatic_contact_streaming import Batch


def test_v6_roundtrip_and_reopen_are_bounded(tmp_path):
    captures = (batch(0), batch(1, (contact(),)), batch(2, (contact(),)))
    path = tmp_path / "v6.npz"
    save_automatic_contacts(cfg(), captures, path)
    reader = open_automatic_contacts(path)
    assert reader.schema_version == 6
    assert len(reader.manifest["policy_hash"]) == 64
    assert len(reader.manifest["code_hash"]) == 64
    assert "source_observation_hash" in reader.manifest
    assert reader.manifest["time_semantics"]["window"] == (
        "half_open_sample_range")
    assert [item.sample_index for item in reader.iter_batches()] == [0, 1, 2]
    assert [item.sample_index for item in reader.iter_batches()] == [0, 1, 2]
    assert len(reader.iter_batches().__next__().contacts) == 0


def test_v6_empty_and_single_last_row_roundtrip(tmp_path):
    path = tmp_path / "v6.npz"
    save_automatic_contacts(cfg(), (), path)
    assert tuple(open_automatic_contacts(path).iter_batches()) == ()
    save_automatic_contacts(cfg(), (batch(7, (contact(),)),), path)
    restored = tuple(open_automatic_contacts(path).iter_batches())
    assert len(restored) == 1
    assert restored[0].sample_index == 7
    assert restored[0].contacts[0].shape0 == 0


def test_v6_member_motion_includes_static_body_and_real_delta(tmp_path):
    states = {"A": {"v_m_s": (1, 0, 0), "omega_rad_s": (0, 0, 0)},
              "B": {"v_m_s": (0, 0, 0), "omega_rad_s": (0, 0, 0)}}
    record = build_state_motion_record(states, states, 0.02)
    original = SimpleNamespace(**{**vars(batch(0)), "member_motion": record})
    path = tmp_path / "motion.npz"
    save_automatic_contacts(cfg(), (original,), path)
    restored = next(open_automatic_contacts(path).iter_batches())
    assert restored.member_motion == record
    assert len(restored.member_motion.members) == 2


def test_v6_impact_motion_columns_roundtrip(tmp_path):
    run = _impact()
    changed = replace(
        run, first_positive_relative_normal_speed_m_s=1.25,
        post_peak_relative_velocity_m_s=(0.1, 0.2, 0.3),
        post_peak_relative_angular_velocity_rad_s=(0.4, 0.5, 0.6),
        substep_time_s=0.002)
    original = _capture()
    original.pair_impact_runs = (changed,)
    path = tmp_path / "impact.npz"
    save_automatic_contacts(cfg(), (original,), path)
    reader = open_automatic_contacts(path)
    assert reader.manifest["array_widths"]["pair_impact_runs"] == 25
    restored = next(reader.iter_batches())
    assert restored.pair_impact_runs == (changed,)


def test_v4_reader_rejects_missing_motion(tmp_path):
    path = tmp_path / "v4.npz"
    save_automatic_contacts(cfg(), (batch(0), batch(1)), path)
    header, rows = _read(path)
    header["schema_version"] = 4
    for item in header["batches"]:
        item.pop("member_motion")
    _rewrite(path, header, rows)
    with pytest.raises(ValueError, match="schema_version"):
        open_automatic_contacts(path)


def test_v6_dict_motion_preserves_source(tmp_path):
    states = {"A": {"v_m_s": (1, 0, 0), "omega_rad_s": (0, 0, 0)}}
    record = build_state_motion_record(states, states, 0.02)
    from dataclasses import asdict
    original = SimpleNamespace(**{**vars(batch(0)),
                                  "member_motion": asdict(record)})
    path = tmp_path / "v4-motion.npz"
    save_automatic_contacts(cfg(), (original,), path)
    restored = next(open_automatic_contacts(path).iter_batches())
    assert restored.member_motion.source == record.source
    assert restored.member_motion.members[0].end_v_m_s == (1, 0, 0)


def test_framed_spool_reopens_and_continues_sequence(tmp_path):
    root = tmp_path / "spool"
    first = BinaryChunkSpool(root, chunk_size=2)
    first.append(Record("event", "a", seq=0))
    first.close()
    resumed = BinaryChunkSpool(root, chunk_size=2, resume=True)
    resumed.append(Record("event", "b", seq=1))
    resumed.close()
    records = tuple(iter_spool_records(root))
    assert [(record.name, record.seq) for record in records] == [
        ("a", 0), ("b", 1)]
    assert resumed.record_count == 2


def test_bounded_queue_refuses_overflow_instead_of_accumulating():
    queue = BoundedRecordQueue(1)
    assert queue.try_put("first")
    assert not queue.try_put("second")
    assert queue.try_get() == "first"


def test_bounded_queue_blocks_producer_until_space_is_available():
    queue = BoundedRecordQueue(1)
    queue.put("first")
    started = __import__("threading").Event()

    def produce():
        started.set()
        queue.put("second", timeout=2)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(produce)
        assert started.wait(1)
        assert not future.done()
        assert queue.try_get() == "first"
        future.result(timeout=2)
    assert queue.try_get() == "second"


def test_runtime_spool_save_recovers_sequence(tmp_path):
    settings = cfg()

    def read(manager, time, duration):
        return Batch(
            int(time * 100), int(time * 100), time, duration,
            shape_labels=tuple(settings.shape_members),
            body_labels=tuple(settings.body_members),
            shape_body=(0, 1), shape_world=(0, 0),
            body_world=tuple(0 for _ in settings.body_members))

    recorder = SimpleNamespace(read=read, reset=lambda: None,
                               close=lambda: None)
    root = tmp_path / "contacts.spool"
    spool = BinaryChunkSpool(root, chunk_size=2)
    runtime = AutomaticContactRuntime(
        settings, recorder, spool_factory=lambda: spool,
        record_reader=iter_spool_records,
        record_factory=lambda name, fields, *, seq: Record(
            "event", name, seq=seq, fields=tuple(fields.items())))
    count = len(settings.body_members)
    manager = SimpleNamespace(get_state_0=lambda: SimpleNamespace(
        body_q=np.zeros((count, 7)), body_qd=np.zeros((count, 6))))
    runtime.capture(manager, 0.01, 0.01)
    runtime.capture(manager, 0.02, 0.01)
    path = tmp_path / "runtime.npz"
    source = tmp_path / "audio_observation.npz"
    source.write_bytes(b"source")
    runtime.set_source_observation_path(source)
    runtime.save(path)
    reader = open_automatic_contacts(path)
    assert [item.sample_index for item in reader.iter_batches()] == [1, 2]
    from sensetwin.runtime.telemetry.provenance import file_sha256
    assert reader.manifest["source_observation_hash"] == file_sha256(source)
    runtime.close()


@pytest.mark.parametrize("include_occupancy", (True, False))
def test_production_batch_member_motion_survives_spool_and_v6(
        tmp_path, include_occupancy):
    from dataclasses import replace
    from sensetwin.sensors.audio.automatic_contact_motion import (
        MemberMotion, MotionRecord,
    )
    from sensetwin.sensors.audio.automatic_contact_runtime_records import (
        record_batch_payload, spool_batches,
    )
    from sensetwin.sensors.audio.automatic_contact_model import (
        PairAcousticSummary,
    )
    from sensetwin.sim.backends.newton_contact_snapshot_records import (
        ControlContactBatch,
    )

    batch = ControlContactBatch(
        0, 0, 0.01, 0.01, (), (), (),
        ("A.shape", "B.shape"), ("A", "B"),
        (0, 1), (0, 0), (0, 0))
    motion = MotionRecord(0.01, "body_state", (MemberMotion(
        "A", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        1.0, 0.0, 0.01, "body_state"),))
    summary = PairAcousticSummary(
        0, 0, 1, 1, 1, 0, 0, 0, 1.0, (0.0, 0.0, 0.0),
        0.0, 0.0, 1.0, (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 1,
        rolling_work_j=0.0, spin_work_j=0.0, slip_speed_m_s=0.0,
        rolling_speed_rad_s=0.0, spin_speed_rad_s=0.0)
    captured = replace(
        batch, member_motion=motion, pair_summaries=(summary,))
    payload = record_batch_payload(captured)
    assert payload["member_motion"]["members"][0]["end_v_m_s"] == [
        1.0, 0.0, 0.0]
    assert payload["pair_summary_occupancy"] == [1]

    root = tmp_path / "production.spool"
    spool = BinaryChunkSpool(root, chunk_size=1)
    if not include_occupancy:
        payload.pop("pair_summary_occupancy")
    spool.append(Record(
        "event", "automatic_contact.batch", seq=0,
        fields=tuple(payload.items())))
    spool.close()
    if not include_occupancy:
        with pytest.raises(ValueError, match="pair_summary_occupancy"):
            tuple(spool_batches(root, iter_spool_records))
        return
    recovered = tuple(spool_batches(root, iter_spool_records))
    assert recovered[0].member_motion == motion
    assert recovered[0].pair_summaries[0].occupancy_packed_bits == 1

    path = tmp_path / "production.npz"
    save_automatic_contacts(cfg(), recovered, path)
    reader = open_automatic_contacts(path)
    restored = next(reader.iter_batches())
    assert restored.member_motion == motion
    assert restored.pair_summaries[0].occupancy_packed_bits == 1


def test_streaming_apply_manifest_has_fixed_metrics(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from sensetwin.sensors.audio import automatic_contact_apply
    from sensetwin.sensors.audio.automatic_contact_stream import (
        run_streaming_apply,
    )

    class Transformer:
        def __init__(self, observation, contacts, events, friction):
            self.core_s = 1.0
            self.pre_roll_s = 0.2
            self.tail_s = 0.2
            self.metrics = {"captured_work_j": 2.0, "allowance_work_j": 3.0,
                            "active_friction_samples": 4,
                            "push_onset_count": 5, "motion_unknown_count": 6}

        def iter_windows(self):
            yield SimpleNamespace(window=SimpleNamespace(batches=(1, 2)))

    monkeypatch.setattr(automatic_contact_apply, "StreamingApplyTransformer",
                        Transformer)
    contacts = tmp_path / "contacts.npz"
    contacts.write_bytes(b"contacts")
    reader = SimpleNamespace(
        path=contacts, manifest={"policy_hash": "p", "code_hash": "c"})
    observation = SimpleNamespace(
        path=tmp_path / "observation.npz", sample_rate=30.0,
        n_samples=60, channel_count=2)
    result = run_streaming_apply(
        reader, tmp_path / "telemetry", observation_reader=observation,
        spool_factory=ChunkSpool, record_factory=Record)
    assert result.event_count == result.friction_chunk_count == 0
    assert result.metrics["captured_work_j"] == 2.0
    assert result.metrics["motion_unknown_count"] == 6
    assert result.metrics["window_count"] == 1
    assert result.policy_hash == "p" and result.code_hash == "c"

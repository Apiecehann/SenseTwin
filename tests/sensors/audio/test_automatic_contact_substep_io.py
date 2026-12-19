"""Pickle-free independent sidecar roundtrip and failure contracts."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_substep_io import (
    ContactSubstepWriter, open_contact_substeps,
)
from sensetwin.sensors.audio.automatic_contact_substep_schema import (
    DTYPES, FIELD_ORDER, ROW_BYTES, WIDTHS,
)
from sensetwin.sim.backends.newton_contact_accumulator_records import (
    PairSubstepForces,
)


def _forces(count=2, start=0):
    arrays = {}
    for name in FIELD_ORDER:
        dtype = np.dtype(DTYPES[name])
        shape = (count, WIDTHS[name]) if WIDTHS[name] > 1 else (count,)
        arrays[name] = np.zeros(shape, dtype=dtype)
    arrays["sequence"] = np.arange(start, start + count, dtype=np.int32)
    arrays["sample_index"] = np.full(count, 3, dtype=np.int32)
    arrays["substep_index"] = np.arange(count, dtype=np.int32)
    arrays["substep_time_s"] = np.asarray(
        [1.125, 1.25][:count], dtype=np.float64)
    arrays["normal_impulse_ns"] = np.full(count, 0.1, dtype=np.float32)
    return PairSubstepForces(arrays)


def test_sidecar_pickle_free_roundtrip_streams_multiple_chunks(tmp_path):
    assert ROW_BYTES == sum(
        np.dtype(DTYPES[name]).itemsize * WIDTHS[name] for name in FIELD_ORDER)
    writer = ContactSubstepWriter(tmp_path)
    writer.append(_forces())
    writer.append(_forces(1, start=2))
    path = tmp_path / "contact_substeps.npz"
    writer.save(path)
    assert not writer.root.exists()
    with ZipFile(path) as archive:
        assert set(archive.namelist()) == {"arrays.npz", "manifest.json"}
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema_version"] == 2
        assert manifest["row_count"] == 3
        assert manifest["row_bytes"] == ROW_BYTES
    with open_contact_substeps(path, batch_rows=2) as reader:
        batches = list(reader.iter_batches())
    assert [len(batch["sequence"]) for batch in batches] == [2, 1]
    restored = {name: np.concatenate([batch[name] for batch in batches])
                for name in FIELD_ORDER}
    assert restored["substep_time_s"].dtype == np.float64
    np.testing.assert_array_equal(
        restored["substep_time_s"].ravel(), [1.125, 1.25, 1.125])
    np.testing.assert_allclose(restored["normal_impulse_ns"], 0.1)
    assert restored["tangential_impulse_ns"].shape == (3, 3)


def test_empty_sidecar_roundtrip(tmp_path):
    writer = ContactSubstepWriter(tmp_path)
    path = tmp_path / "contact_substeps.npz"
    writer.save(path)
    with open_contact_substeps(path) as reader:
        assert list(reader.iter_batches()) == []


def test_overflow_rejects_without_publishing_sidecar(tmp_path):
    writer = ContactSubstepWriter(tmp_path)
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        writer.append(PairSubstepForces({}, True, 2, 2))
    writer.close()
    assert not writer.root.exists()


def test_object_arrays_are_rejected(tmp_path):
    writer = ContactSubstepWriter(tmp_path)
    arrays = _forces().arrays
    arrays["world"] = np.asarray([object()], dtype=object)
    with pytest.raises(ValueError, match="invalid substep force array"):
        writer.append(PairSubstepForces(arrays))
    writer.close()


@dataclass(frozen=True)
class _Batch:
    sample_index: int = 0
    capture_sequence: int = 200
    shape_labels: tuple = ("a", "b")
    body_labels: tuple = ("body_a", "body_b")
    time_s: float = 0.02
    duration_s: float = .02
    dropped_samples: int = 0
    contacts: tuple = ()
    contact_body_poses: tuple = ()
    event_body_poses: tuple = ()
    member_motion: object = None
    shape_body: tuple = (0, 1)
    shape_world: tuple = (0, 0)
    body_world: tuple = (0, 0)
    pair_summaries: tuple = ()
    pair_impact_runs: tuple = ()


def _measured(forces, batch, count=0):
    from tests.sensors.audio.test_automatic_contact_points import _batch

    points = _batch(count).contact_points
    for key in ("sequence", "substep_time_s", "sample_index"):
        del points[key]
    points["duration_s"][:] = batch.duration_s / 2
    points["point_world_m"] = np.full((count, 3), -0., np.float32)
    return replace(forces, contact_points=points)


class _Recorder:
    def __init__(self):
        self.batch = _Batch()

    def read(self, _manager, time_s, duration_s):
        self.batch = replace(
            self.batch, time_s=time_s, duration_s=duration_s)
        return self.batch

    def read_acoustic_summary(self, _time_s):
        return SimpleNamespace(
            summaries=(), impact_runs=(), overflowed=False,
            dropped_impact_runs=0, dropped_contact_rows=0,
            substep_forces=_measured(_forces(), self.batch), substep_count=2)

    def reset(self):
        pass

    def close(self):
        pass


class _SequenceRecorder(_Recorder):
    def __init__(self):
        self.index = 0

    def read(self, _manager, time_s, duration_s):
        self.batch = _Batch(
            sample_index=self.index,
            capture_sequence=(self.index + 1) * 200,
            time_s=time_s)
        self.index += 1
        self.batch = replace(
            self.batch, time_s=time_s, duration_s=duration_s)
        return self.batch

    def read_acoustic_summary(self, _time_s):
        forces = _forces()
        forces.arrays["sample_index"].fill(self.batch.sample_index)
        return SimpleNamespace(
            summaries=(), impact_runs=(), overflowed=False,
            dropped_impact_runs=0, dropped_contact_rows=0,
            substep_forces=_measured(forces, self.batch), substep_count=2)


def _runtime_cfg():
    return SimpleNamespace(
        shape_members={"a": "A", "b": "B"},
        body_members={"body_a": "A", "body_b": "B"},
        external_shapes=(), ignored_shapes=(), external_radii_m={},
        body_to_member={"A": {}, "B": {}}, summary_capacity=8,
        impact_run_capacity=8, capture_substeps=True)


def test_runtime_streams_sidecar_and_reset_cleans_unpublished_spool(
        monkeypatch, tmp_path):
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        AutomaticContactRuntime,
    )

    from sensetwin.sensors.audio import automatic_contact_io as module
    monkeypatch.setattr(module, "save_automatic_contacts", lambda *args: None)
    runtime = AutomaticContactRuntime(
        _runtime_cfg(), _Recorder(), substep_root=tmp_path)
    runtime._with_motion = lambda manager, batch, time: batch
    runtime.capture(None, 0.02, 0.02)
    assert runtime.sample_index == 1
    runtime.save(tmp_path / "automatic_contacts.npz")
    path = tmp_path / "contact_substeps.npz"
    assert path.is_file()
    with open_contact_substeps(path) as reader:
        sequence = next(reader.iter_batches())["sequence"]
        assert sequence.tolist() == [[200], [200]]
    runtime.recorder.batch = _Batch(sample_index=1)
    runtime.capture(None, 0.04, 0.02)
    spool = runtime._substep_writer.root
    runtime.reset()
    assert runtime.sample_index == 0
    assert not spool.exists()
    runtime.close()


def test_runtime_binds_many_control_batches_to_global_capture_sequence(
        monkeypatch, tmp_path):
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        AutomaticContactRuntime,
    )

    from sensetwin.sensors.audio import automatic_contact_io as module
    monkeypatch.setattr(module, "save_automatic_contacts", lambda *args: None)
    runtime = AutomaticContactRuntime(
        _runtime_cfg(), _SequenceRecorder(), substep_root=tmp_path)
    runtime._with_motion = lambda manager, batch, time: batch
    for sample in range(1, 4):
        runtime.capture(None, sample / 30.0, 1.0 / 30.0)
    runtime.save(tmp_path / "automatic_contacts.npz")
    with open_contact_substeps(tmp_path / "contact_substeps.npz") as reader:
        arrays = next(reader.iter_batches())
    assert arrays["sample_index"].reshape(-1).tolist() == [0, 0, 1, 1, 2, 2]
    assert arrays["sequence"].reshape(-1).tolist() == [200, 200, 400, 400,
                                                      600, 600]
    runtime.close()


class _PointRecorder(_SequenceRecorder):
    def read_acoustic_summary(self, time):
        summary = super().read_acoustic_summary(time)
        summary.substep_forces = _measured(
            _forces(0), self.batch, 2 if self.index == 1 else 0)
        return summary


def test_disk_stream_matches_live_including_empty_intervals(tmp_path):
    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    from sensetwin.sensors.audio.automatic_contact_points import (
        require_lossless,
    )
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        AutomaticContactRuntime,
    )

    records = []
    spool = SimpleNamespace(
        root=tmp_path, close=lambda: None, append=records.append)
    runtime = AutomaticContactRuntime(
        AutomaticContactCfg(capture_substeps=True), _PointRecorder(),
        substep_root=tmp_path, spool_factory=lambda: spool,
        record_reader=lambda root: records,
        record_factory=lambda name, fields, seq: SimpleNamespace(
            name=name, fields=fields))
    runtime._with_motion = lambda manager, batch, time: batch
    live = []
    for time in (.02, .04):
        runtime.capture(None, time, .02)
        runtime.capture(None, time, .02)
        live.append(runtime.live_batch())
    path = tmp_path / "contacts.npz"
    runtime.save(path)
    runtime.reset()
    assert runtime.live_batch() is None
    replay = list(open_automatic_contacts(path).iter_batches())
    assert replay[1].contact_points["point_count"].tolist() == [0, 0]
    for original, restored in zip(live, replay, strict=True):
        require_lossless(original, restored)


def test_missing_points_rejected_before_append(tmp_path):
    from sensetwin.sensors.audio.automatic_contact_runtime import (
        AutomaticContactRuntime,
    )

    recorder = _Recorder()
    raw = recorder.read_acoustic_summary(0.02)
    raw.substep_forces = _forces()
    recorder.read_acoustic_summary = lambda time: raw
    runtime = AutomaticContactRuntime(
        _runtime_cfg(), recorder, substep_root=tmp_path)
    with pytest.raises(ValueError, match="recapture"):
        runtime.capture(None, .02, .02)
    assert runtime.sample_index == 0
    assert runtime.live_batch() is None
    assert not list(tmp_path.iterdir())


def test_summary_archive_cannot_supply_points(tmp_path):
    from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts, save_automatic_contacts,
    )
    from tests.sensors.audio.automatic_contact_fixtures import batch

    path = tmp_path / "summary.npz"
    save_automatic_contacts(AutomaticContactCfg(), (batch(0),), path)
    restored, = open_automatic_contacts(path).iter_batches()
    assert restored.contact_points is None

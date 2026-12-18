"""CPU end-to-end automatic-contact capture, persistence and group render."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import group_cases as cases
from fixtures import make_renderer
from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    AutomaticContactBatch,
)
from tests.sensors.audio.automatic_contact_reader_fixtures import (
    load_automatic_contacts,
)
from sensetwin.runtime.telemetry import (
    BinaryChunkSpool, Record, iter_spool_records,
)
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import BoundaryLoad
from sensetwin.sim.backends.newton_contact_snapshot import (
    ControlBodyPose,
    ControlContactBatch,
    ControlContactSample,
)

DT = 0.01
EVENT_TIME = 4 * DT
EVENT_POSITION = (0.01, 0.02, 0.03)


class _Recorder:
    def __init__(self, batches):
        self._batches = iter(batches)
        self.closed = False

    def read(self, manager, time_s, duration_s):
        return next(self._batches)

    def reset(self):
        return None

    def close(self):
        self.closed = True


def _cfg(external=False):
    transforms = {
        member: {
            "position_m": [0.0, 0.0, 0.0],
            "quaternion_world_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
        for member in ("bench", "A")
    }
    values = dict(
        shape_members={"bench.shape": "bench", "A.shape": "A"},
        body_members={"bench_body": "bench", "A_body": "A"},
        external_shapes=(),
        ignored_shapes=("ground",),
        external_radii_m={},
        body_to_member=transforms,
        establish_force_n=5.0,
        release_force_n=1.0,
        establish_speed_m_s=1.0,
        min_duration_s=2 * DT,
        release_duration_s=DT,
        capture_radius_m=0.001,
        preload_window_s=DT,
    )
    if external:
        values.update(
            shape_members={"A.shape": "A"},
            body_members={"A_body": "A"},
            ignored_shapes=(),
            external_shapes=("ground",),
            external_radii_m={"ground": 0.5},
            body_to_member={"A": transforms["A"]},
        )
    return AutomaticContactCfg(**values)


def _pose(body_id, position=(0.0, 0.0, 0.0)):
    world = -1 if body_id == 2 else 0
    return ControlBodyPose(
        world, body_id, position, (0.0, 0.0, 0.0, 1.0),
    )


def _contact(external=False):
    first_shape, first_body = (1, 1) if external else (0, 0)
    second_shape, second_body = (2, -1) if external else (1, 1)
    return ControlContactSample(
        0, first_shape, second_shape, first_body, second_body,
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -10.0), (0.0, 0.0, 0.0),
    )


def _event_position(index):
    return {3: EVENT_POSITION}.get(index, (0.0, 0.0, 0.0))


def _contact_poses(external):
    return (_pose(1),) if external else (_pose(0), _pose(1))


def _batch(index, external=False, empty=False):
    contacts = () if empty else (_contact(external),)
    return ControlContactBatch(
        index,
        index * 200,
        (index + 1) * DT,
        DT,
        contacts,
        _contact_poses(external),
        (_pose(0, _event_position(index)),
         _pose(1, _event_position(index)), _pose(2)),
        ("bench.shape", "A.shape", "ground", "ignored"),
        ("bench_body", "A_body", ""),
        (0, 1, 2, 2),
        (0, 0, -1, 0),
        (0, 0, -1),
    )


def _artifact(tmp_path, cfg, batches):
    spool = BinaryChunkSpool(tmp_path / "contacts.spool", chunk_size=2)
    count = len(batches[0].body_labels)
    poses = np.zeros((count, 7))
    poses[:, 3] = 1.0
    manager = SimpleNamespace(get_state_0=lambda: SimpleNamespace(
        body_q=poses, body_qd=np.zeros((count, 6))))
    runtime = AutomaticContactRuntime(
        cfg, _Recorder(batches), spool_factory=lambda: spool,
        record_reader=iter_spool_records,
        record_factory=lambda name, fields, *, seq: Record(
            "event", name, seq=seq, fields=tuple(fields.items())))
    for batch in batches:
        runtime.capture(manager, batch.time_s, batch.duration_s)
    path = tmp_path / "automatic_contacts.npz"
    runtime.save(path)
    runtime.close()
    artifact = load_automatic_contacts(path)
    assert all(isinstance(batch, AutomaticContactBatch)
               for batch in artifact.batches)
    assert len(artifact.batches) == len(batches)
    assert [bool(batch.contacts) for batch in artifact.batches] == [
        bool(batch.contacts) for batch in batches]
    assert artifact.manifest["schema_version"] == 6
    assert artifact.manifest["time_semantics"]["batch_time"] == "control_end"
    assert not artifact.manifest["missing"]["capture_gap_count"]
    return artifact


def _observation(objects, event, **fields):
    fields.setdefault("contact_mu", 0.35)
    return CausalSceneObservation(
        "group_impact",
        0.1,
        4800,
        7,
        group_objects=objects,
        events=(event,),
        power_w_48k=np.ones(4800),
        **fields,
    )


def _event(port_a, port_b):
    return DiscreteStrikeEvent(
        EVENT_TIME,
        0.001,
        contact=cases.strike(port_a, port_b, EVENT_TIME),
    )


def _assert_render(observation):
    pcm, metadata = make_renderer().render_stream_window(observation)
    assert pcm.shape == (observation.n_samples,)
    assert pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert float(np.max(np.abs(pcm))) > 0.0
    budget = metadata["pressure_budget"]
    assert budget["credited_work_j"] > 0.0
    assert budget["source_reference_energy_j"] <= budget["credited_work_j"] * (
        1.0 + 1e-12)
    assert not budget["clipped"]


def test_control_capture_roundtrip_applies_and_renders_automatic_hold(
        tmp_path):
    cfg = _cfg()
    captures = tuple(_batch(i, empty=i == 0) for i in range(4))
    artifact = _artifact(tmp_path, cfg, captures)
    assert all(batch.pair_summaries == ()
               and batch.pair_impact_runs == ()
               for batch in artifact.batches)
    assert [batch.capture_sequence for batch in artifact.batches] == [
        0, 200, 400, 600,
    ]
    objects = (
        cases.member("bench", cases.plate_scene()),
        cases.member("A", cases.port_scene()),
    )
    telemetry = ContactRecord.sustained(
        0.0, 0.1, 1.0,
        port_a="bench.plate.p0", port_b="A.plate.p0",
        normal=(0.0, 0.0, -1.0), source="telemetry",
    )
    observation = _observation(
        objects, _event("bench.plate.p0", "A.plate.p0"),
        group_holds=(telemetry,),
    )
    applied, diagnostics = apply_automatic_contact_window(
        observation, artifact)
    assert diagnostics["telemetry_replaced"] == 1
    assert applied.group_auto_measured is True
    assert len(applied.group_holds) == 1
    assert applied.group_holds[0].source == "automatic"
    assert len(applied.group_preloads) == 1
    preload = applied.group_preloads[0]
    assert preload.source == "newton_control_step"
    assert preload.normal_force_n == pytest.approx(10.0)
    assert preload.window_start_s == pytest.approx(3 * DT)
    assert preload.window_end_s == pytest.approx(EVENT_TIME)
    assert preload.position_m == pytest.approx(EVENT_POSITION)
    assert len(applied.group_object_frames) == 1
    frame = applied.group_object_frames[0]
    assert frame.time_s == pytest.approx(EVENT_TIME)
    assert all(member.pose.position == pytest.approx(EVENT_POSITION)
               for member in frame.objects)
    _assert_render(applied)


def test_external_support_roundtrip_applies_and_renders_side_load(tmp_path):
    cfg = _cfg(external=True)
    artifact = _artifact(
        tmp_path, cfg, tuple(_batch(i, external=True) for i in range(4)))
    objects = (cases.member("A", cases.port_scene()),)
    observation = _observation(
        objects,
        _event("A.plate.p0", "A.plate.p0"),
        group_loads=(BoundaryLoad("A.plate.p0", (1.0, 0.0, 0.0)),),
        contact_mu=0.5,
    )
    applied, diagnostics = apply_automatic_contact_window(
        observation, artifact)
    assert diagnostics["automatic_supports"] == 1
    assert applied.group_auto_measured is True
    assert not applied.group_holds
    assert len(applied.group_supports) == 1
    assert len(applied.group_support_preloads) == 1
    preload = applied.group_support_preloads[0]
    assert preload.source == "newton_control_step"
    assert preload.normal_force_n == pytest.approx(10.0)
    assert preload.window_start_s == pytest.approx(3 * DT)
    assert preload.window_end_s == pytest.approx(EVENT_TIME)
    assert len(applied.group_object_frames) == 1
    assert applied.group_object_frames[0].time_s == pytest.approx(EVENT_TIME)
    _assert_render(applied)

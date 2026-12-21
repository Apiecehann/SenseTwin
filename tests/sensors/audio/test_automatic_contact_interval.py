"""Round-trip measured and invalid clocked rows without inventing loads."""

from dataclasses import replace
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.automatic_contact_cfg import (
    AutomaticContactCfg, recorder_options,
)
from sensetwin.runtime.runner.run_task_audio import _record
from sensetwin.runtime.telemetry import BinaryChunkSpool, iter_spool_records
from sensetwin.sensors.audio import rigid_work
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_point_io import (
    PointCursor, PointReader, write_points,
)
from sensetwin.sensors.audio.automatic_contact_points import require_lossless
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from sensetwin.sensors.audio.automatic_contact_solve import seal
from sensetwin.sensors.audio.online_pbr import _rebase
from tests.sim import test_newton_contact_snapshot as latest
from tests.sim.test_newton_contact_accumulator import _contacts
from tests.sim.test_newton_contact_interval import _recorder
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import (
    capture, impact_events, motion_record, moving,
)


DT = 1 / 6000


def _drain(runtime, manager, index, steps):
    recorder = runtime.recorder
    recorder.seek_acoustic_clock(index * 2 * DT, index)
    for contacts in steps:
        recorder.capture(contacts, manager.state, DT, state_post=manager.state)
    runtime.capture(manager, (index + 1) * 2 * DT, 2 * DT)
    return runtime.live_batch()


def _capture(manager, runtime):
    load = (0., 0., 10., 0., 0., 0.)
    measured = _contacts([(0, 1)], [load])
    invalid = _contacts([(0, 1)], [load], [(0., 0., np.nan)])
    silence = _contacts([], [])
    return (
        _drain(runtime, manager, 0, (measured, invalid)),
        _drain(runtime, manager, 1, (invalid, silence)),
        _drain(runtime, manager, 2, (invalid, measured)),
    )


@pytest.fixture
def archive(tmp_path):
    model = latest._model()
    model.body_world.numpy()[:] = 0
    manager = latest._Manager(model)
    cfg = AutomaticContactCfg(
        shape_members={"s0": "A", "s1": "B"},
        body_members={"A": "A", "bench": "B"},
        body_to_member={"A": {}, "B": {}}, capture_substeps=True)
    assert recorder_options(cfg)["tolerate_invalid"]
    runtime = AutomaticContactRuntime(
        cfg, _recorder(manager), substep_root=tmp_path)
    runtime.attach_spool_factory(
        lambda: BinaryChunkSpool(tmp_path / "automatic_contact.spool"),
        record_reader=iter_spool_records, record_factory=_record)
    path = tmp_path / "automatic_contacts.npz"
    try:
        batches = _capture(manager, runtime)
        runtime.save(path)
        runtime.reset()
    finally:
        runtime.close()
    return batches, open_automatic_contacts(path)


def test_invalid_rows_do_not_enter_measured_impulses(archive):
    batches, reader = archive
    assert reader.manifest["point_stream"] == 3
    reader.require_interval_evidence()
    for live, saved in zip(batches, reader.iter_batches(), strict=True):
        require_lossless(live, saved)
        raw = saved.contact_points
        assert raw["fault_count"].sum() == 1
        assert np.isnan(raw["fault_normal_a_to_b"][0, 2])
        assert len(raw["force_on_body0_world_n"]) == len(saved.pair_summaries)
        assert raw["duration_s"].tolist() == [DT, DT]
    report = rigid_work.begin("trace").capture(batches[0].contact_points, 0)
    assert not report.available
    assert report.result()["substeps"][1]["pairs"][0]["fault_code"] == 1
    reader.manifest["point_stream"] = 2
    with pytest.raises(ValueError, match="unavailable"):
        reader.require_interval_evidence()


def test_archive_version_and_clock(archive):
    batches, _ = archive
    header = {}
    stream = BytesIO()
    write_points(stream, lambda: batches, header, None, True)
    with ZipFile(stream) as zipped:
        reader = PointReader(zipped, dict(header, point_stream=2))
        with pytest.raises(ValueError, match="undeclared interval"):
            reader.attach(replace(batches[0], contact_points=None))
    cursor = PointCursor()
    shifted = _rebase(batches[1], 2 * DT)
    cursor.accept(shifted)
    batches[1].contact_points["fault_code"][0] = 4
    with pytest.raises(ValueError, match="inconsistent solve"):
        _rebase(batches[1], 2 * DT)


@pytest.mark.parametrize("field", ["pose0", "gap_valid", "fault_code",
                                   "post_relative_velocity_m_s"])
def test_incomplete_interval_rejected(archive, field):
    batches, _ = archive
    data = batches[0].contact_points
    del data[field]
    seal(data)
    with pytest.raises(ValueError, match="missing interval"):
        PointCursor().accept(batches[0])


def test_fault_absence_cannot_retrigger_impact():
    from tests.sensors.audio.test_automatic_contact_acoustics import derive
    gap = [capture(i, member_motion=motion_record(0.)) for i in range(2, 7)]
    for batch in gap:
        batch.contact_points = dict(
            fault_world=[0], fault_shape0=[0], fault_shape1=[1],
            fault_count=[1], fault_code=[1])
    events, _ = impact_events(moving(), *gap, moving(7))
    assert len(events) == 1
    result = derive((moving(), *gap, moving(7)))
    assert len(result.strikes) == 1
    assert len({r.segment_id for r in result.friction_sources}) == 1

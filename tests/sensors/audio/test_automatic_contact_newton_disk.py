"""Real Newton CPU capture through production recording and replay."""
from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.runtime.runner.run_task_audio import _record
from sensetwin.runtime.telemetry import BinaryChunkSpool, iter_spool_records
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_points import require_lossless
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from sensetwin.sim.backends import newton_contact_snapshot as snapshot
from tests.sim.test_contact_observability import DT, _box, _mjwarp
from tests.sim.test_newton_contact_snapshot import _Manager


@pytest.fixture
def scene(monkeypatch, tmp_path, request):
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        builder.begin_world()
        _box(builder, 0.099)
        builder.end_world()
        model = builder.finalize(device="cpu")
        manager = _Manager(model)
        manager.state = model.state()
        manager.pipeline = newton.CollisionPipeline(
            model, rigid_contact_max=32)
        manager._contacts = manager.pipeline.contacts()
        manager._solver = _mjwarp(model)
        monkeypatch.setattr(snapshot, "resolve_symbol", lambda _: (manager,))
        capacity = getattr(request, "param", 16)
        runtime = _runtime(manager, tmp_path, capacity)
        try:
            yield manager, runtime
        finally:
            runtime.close()


def _runtime(manager, root, capacity):
    recorder = snapshot.LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"), 8, 8,
        capture_substeps=True, substep_force_capacity=capacity)
    assert recorder.bind_ready()
    recorder.seek_acoustic_clock(0., 0)
    ground, box = recorder.shape_labels
    cfg = AutomaticContactCfg(
        shape_members={box: "box"},
        body_members={recorder.body_labels[0]: "box"},
        body_to_member={"box": {}}, external_shapes=(ground,),
        external_radii_m={ground: 1.0}, capture_substeps=True,
        summary_capacity=8, impact_run_capacity=8,
        substep_force_capacity=capacity)
    runtime = AutomaticContactRuntime(cfg, recorder, substep_root=root)
    runtime.attach_spool_factory(
        lambda: BinaryChunkSpool(root / "automatic_contact.spool"),
        record_reader=iter_spool_records, record_factory=_record)
    return runtime


def _step(manager):
    before = manager.state
    manager.state = manager.model.state()
    manager.pipeline.collide(before, manager._contacts)
    snapshot.preserve_solved_contact_pre_step(before)
    manager._solver.step(before, manager.state, manager.model.control(),
                         manager._contacts, DT)
    snapshot.capture_solved_contacts(before, DT)
    solved = manager.automatic_contact_recorder.solved
    count = int(solved.rigid_contact_count.numpy()[0])
    return solved.force.numpy()[:count].copy()


def _update_body(manager):
    newton.eval_fk(manager.model, manager.state.joint_q,
                   manager.state.joint_qd, manager.state)


def test_newton_point_archive(scene, tmp_path):
    manager, runtime = scene
    manager.state.joint_qd.numpy()[0] = 0.125
    _update_body(manager)
    raw = np.concatenate([_step(manager), _step(manager)])
    runtime.capture(manager, 2 * DT, 2 * DT)
    first = runtime.live_batch()
    runtime.recorder.seek_acoustic_clock(2 * DT, 1)
    manager.state.joint_q.numpy()[2] = 1.0
    _update_body(manager)
    assert len(_step(manager)) == 0
    runtime.capture(manager, 3 * DT, DT)
    second = runtime.live_batch()
    path = tmp_path / "automatic_contacts.npz"
    runtime.save(path)
    runtime.reset()
    replay, quiet = open_automatic_contacts(path).iter_batches()
    require_lossless(first, replay)
    require_lossless(second, quiet)
    for name, values in first.substep_forces.items():
        assert values.tobytes() == replay.substep_forces[name].tobytes()
    points = replay.contact_points
    assert points["point_count"].tolist() == [4, 4]
    assert points["sequence"].tolist() == [2, 2]
    assert points["substep_time_s"].tolist() == [DT, 2 * DT]
    assert np.all(raw[:, 2] < 0)
    assert np.all(raw[:4, 0] > 0)
    assert np.all(points["relative_velocity_m_s"][:4, 0] == -0.125)
    assert points["force_on_body0_world_n"].tobytes() == raw[:, :3].tobytes()
    torque = points["torque_on_body0_contact_nm"]
    assert torque.tobytes() == raw[:, 3:].tobytes()
    assert quiet.contact_points["point_count"].tolist() == [0]
    assert quiet.contact_points["sequence"].tolist() == [3]
    assert quiet.contact_points["sample_index"].tolist() == [1]
    assert quiet.contact_points["substep_time_s"].tolist() == [3 * DT]


@pytest.mark.parametrize("scene", [1], indirect=True)
def test_newton_point_overflow_blocks_publication(scene, tmp_path):
    manager, runtime = scene
    assert len(_step(manager)) == 4
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        runtime.capture(manager, DT, DT)
    assert runtime.live_batch() is None
    assert runtime.sample_index == 0
    assert not list(tmp_path.iterdir())


def test_newton_wrong_control_duration_rejected(scene, tmp_path):
    manager, runtime = scene
    _step(manager)
    with pytest.raises(ValueError, match="clock disagrees"):
        runtime.capture(manager, 2 * DT, 2 * DT)
    assert runtime.live_batch() is None
    assert not list(tmp_path.iterdir())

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
        _box(builder, 2.)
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


def _elliptic(manager):
    manager._solver = newton.solvers.SolverMuJoCo(
        manager.model, cone="elliptic", use_mujoco_contacts=False,
        nconmax=16, njmax=64)


def _normal(batch):
    from sensetwin.sensors.audio.automatic_contact_impact_lineage import (
        normal_binding,
    )
    from sensetwin.sensors.audio.automatic_contact_point_binding import (
        bind_window,
    )

    binding, = bind_window((batch,), (), {})
    return normal_binding(binding, interactions={(0, (0, 1))}).clock


def test_simultaneous_export_replays_exactly(scene, tmp_path):
    manager, runtime = scene
    _elliptic(manager)
    _step(manager)
    _step(manager)
    runtime.capture(manager, 2 * DT, 2 * DT)
    first = runtime.live_batch()
    path = tmp_path / "automatic_contacts.npz"
    runtime.save(path)
    replay, = open_automatic_contacts(path).iter_batches()
    require_lossless(first, replay)
    steps = _normal(first)
    assert steps == _normal(replay)
    a, b = steps
    x, = a.coupled_solves
    y, = b.coupled_solves
    assert x.solve_id != y.solve_id
    assert x.points == a.points
    assert y.points == b.points
    assert len(x.points) == 4


def _runtime(manager, root, capacity):
    recorder = snapshot.LatestContactRecorder(
        manager, SimpleNamespace(PHYSICS_READY="ready"), 8, 8,
        capture_substeps=True, substep_force_capacity=capacity)
    assert recorder.bind_ready()
    recorder.seek_acoustic_clock(0., 0)
    ground, box, quiet = recorder.shape_labels
    cfg = AutomaticContactCfg(
        shape_members={box: "box", quiet: "quiet"},
        body_members=dict(zip(recorder.body_labels, ("box", "quiet"))),
        body_to_member={"box": {}, "quiet": {}}, external_shapes=(ground,),
        external_radii_m={ground: 1.0}, capture_substeps=True,
        summary_capacity=8, impact_run_capacity=8,
        substep_force_capacity=capacity)
    runtime = AutomaticContactRuntime(cfg, recorder, substep_root=root)
    runtime.attach_spool_factory(
        lambda: BinaryChunkSpool(root / "automatic_contact.spool"),
        record_reader=iter_spool_records, record_factory=_record)
    return runtime


def _step(manager, *, in_place=False):
    before = manager.state
    manager.state = manager.model.state()
    manager.pipeline.collide(before, manager._contacts)
    snapshot.preserve_solved_contact_pre_step(before)
    manager._solver.step(before, manager.state, manager.model.control(),
                         manager._contacts, DT)
    if in_place:
        wp.copy(before.body_q, manager.state.body_q)
        wp.copy(before.body_qd, manager.state.body_qd)
    post = before if in_place else manager.state
    snapshot.capture_solved_contacts(before, DT, state_post=post)
    solved = manager.automatic_contact_recorder.solved
    count = int(solved.rigid_contact_count.numpy()[0])
    return solved.force.numpy()[:count].copy()


def _update_body(manager):
    newton.eval_fk(manager.model, manager.state.joint_q,
                   manager.state.joint_qd, manager.state)


@pytest.mark.parametrize("in_place", [False, True])
def test_newton_point_archive(scene, tmp_path, in_place):
    manager, runtime = scene
    manager.state.joint_qd.numpy()[0] = 0.125
    _update_body(manager)
    center = manager.state.body_q.numpy()[0, :3].copy()
    first_raw = _step(manager, in_place=in_place)
    twist = manager.state.body_qd.numpy()[0].copy()
    raw = np.concatenate([first_raw, _step(manager)])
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
    assert not any(step.coupled_solves for step in _normal(first))
    assert _normal(quiet)[0].coupled_solves == ()
    for name, values in first.substep_forces.items():
        assert values.tobytes() == replay.substep_forces[name].tobytes()
    points = replay.contact_points
    assert points["point_count"].tolist() == [4, 4]
    assert points["sequence"].tolist() == [2, 2]
    assert points["substep_time_s"].tolist() == [DT, 2 * DT]
    arms = points["point_world_m"][:4] - center
    expected = -twist[:3] - np.cross(twist[3:], arms)
    np.testing.assert_allclose(points["post_relative_velocity_m_s"][:4],
                               expected, atol=1e-7)
    assert np.all(points["post_relative_angular_velocity_rad_s"][:4]
                  == -twist[3:])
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


@pytest.mark.parametrize("field", [
    "post_relative_velocity_m_s", "post_relative_angular_velocity_rad_s",
])
def test_removing_endpoint_breaks_checksum(scene, field):
    from sensetwin.sensors.audio.automatic_contact_point_io import PointCursor

    manager, runtime = scene
    _step(manager)
    runtime.capture(manager, DT, DT)
    batch = runtime.live_batch()
    del batch.contact_points[field]
    with pytest.raises(ValueError, match="inconsistent solve evidence"):
        PointCursor().accept(batch)


def test_old_point_stream_requires_recapture():
    from sensetwin.sensors.audio.automatic_contact_point_io import PointReader

    archive = SimpleNamespace(namelist=lambda: ["contact_points.bin"])
    with pytest.raises(ValueError, match="recapture"):
        PointReader(archive, {"point_stream": 1})


def test_newton_wrong_control_duration_rejected(scene, tmp_path):
    manager, runtime = scene
    _step(manager)
    with pytest.raises(ValueError, match="clock disagrees"):
        runtime.capture(manager, 2 * DT, 2 * DT)
    assert runtime.live_batch() is None
    assert not list(tmp_path.iterdir())


def _bound(batch, registry):
    from sensetwin.sensors.audio.automatic_contact_model import (
        AutomaticContactPolicy,
    )
    from sensetwin.sensors.audio.automatic_contact_point_binding import (
        bind_window,
    )
    from sensetwin.sensors.audio.automatic_contact_point_context import (
        with_context,
    )

    bindings = bind_window((batch,), (), {})
    policy = AutomaticContactPolicy(derive_geometry_limits=False)
    ports = SimpleNamespace(authored=())
    binding, = with_context(bindings, (batch,), registry, policy, ports)
    return binding


def test_silent_motion_and_frozen_pose_clock(scene, tmp_path):
    from dataclasses import replace
    from sensetwin.sensors.audio.automatic_contact_pose_track import step_poses

    manager, runtime = scene
    before = manager.state.body_q.numpy().copy()
    _step(manager, in_place=True)
    middle = manager.state.body_q.numpy().copy()
    _step(manager)
    runtime.capture(manager, 2 * DT, 2 * DT)
    batch = runtime.live_batch()
    registry = runtime.resolved_registry
    live = _bound(batch, registry)
    path = tmp_path / "automatic_contacts.npz"
    runtime.save(path)
    replay, = open_automatic_contacts(path).iter_batches()
    require_lossless(batch, replay)
    saved = _bound(replay, registry)
    assert len(batch.contact_body_poses) == 1
    assert before[1, 2] != middle[1, 2]
    assert len(live.context.event_body_poses) == 2
    batch.contact_points["body_pose_pre"][:] = 0
    for binding in (live, saved):
        for step, want in zip(binding.clock, (before, middle), strict=True):
            poses = step_poses(binding, step)
            assert [p.body_id for p in poses] == [0, 1]
            np.testing.assert_array_equal(
                [p.position_world_m for p in poses], want[:, :3])
    with pytest.raises(ValueError, match="foreign pose step"):
        step_poses(live, saved.clock[0])
    early = replace(live.clock[0], end_s=DT / 2)
    with pytest.raises(ValueError, match="clock mismatch"):
        step_poses(replace(live, clock=(early,)), early)
    missing = replace(replay, event_body_poses=replay.event_body_poses[:1])
    with pytest.raises(ValueError, match="control endpoint poses"):
        _bound(missing, registry)
    replay.contact_points["body_pose_pre"][1, 1] = before[1]
    with pytest.raises(ValueError, match="inconsistent solve evidence"):
        _bound(replay, registry)
    replay.contact_points["body_pose_pre"] = before[None]
    with pytest.raises(ValueError, match="pose layout"):
        _bound(replay, registry)
    del replay.contact_points["body_pose_pre"]
    with pytest.raises(ValueError, match="missing step poses"):
        _bound(replay, registry)

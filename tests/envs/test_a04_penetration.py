"""Audit the A04 rigid transfer using the native solver contact clock."""

import os
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Roles:
    blade: tuple
    patty: tuple
    source: tuple
    target: tuple
    body: int
    thickness_mm: float


def _roles(env):
    from newton import GeoType
    from sensetwin.envs.sim2real_bench import audio_ports as ports
    from sensetwin.envs.sim2real_bench.aud04_assets import BLADE_Z_OFFSET

    header = env._preview_audio.evidence.header
    model = header["observer_model"]
    rows = ports.collider_inputs(env._contact_audio_observer)
    registry = ports.surfaces(dict(header, task=env.task.task_id,
                                   colliders=rows))
    spatula, source = header["specs"]["blade_plate"]
    patty, target = header["specs"]["patty_target"]
    heel = ports._surface(
        model, rows, spatula, "heel", "stainless_steel", GeoType.BOX,
        (.006, .032, .00023), (.104, 0, BLADE_Z_OFFSET + .00023))
    blade = (heel.shape, *sorted(set(registry).intersection(spatula)))
    assert len(blade) == 3
    owners = [_owner(model, ids) for ids in (blade, patty, source, target)]
    assert len(set(owners)) == 4
    return Roles(blade, tuple(patty), tuple(source), tuple(target),
                 heel.body, 2000 * heel.scale[2])


def _owner(model, ids):
    bodies = {model["shape_body"][i] for i in ids}
    assert len(bodies) == 1, f"expected one collider owner for {ids}"
    body, = bodies
    assert body >= 0
    return body


def _sample(points, depths, roles, step):
    counts = points["point_count"]
    assert len(counts) == len(depths)
    sub = np.repeat(np.arange(len(counts)), counts)
    row = points["solver_row"]
    assert np.all(row >= 0)
    gap = np.stack(depths)[sub, row] * 1000
    assert np.isfinite(gap).all()
    normal = points["normal_a_to_b"]
    force = points["force_on_body0_world_n"]
    load = -np.sum(normal * force, axis=1)
    a, b = points["shape0"], points["shape1"]
    i, = np.flatnonzero(points["pose_body"] == roles.body)
    rotations = Rotation.from_quat(points["body_pose_pre"][:, i, 3:])
    up = rotations.apply([0, 0, 1])[sub]
    nz = np.sum(normal * up, axis=1)
    swap = np.isin(b, roles.patty)
    return np.column_stack((
        step * len(counts) + sub, np.where(swap, b, a),
        np.where(swap, a, b), gap, load, np.where(swap, -nz, nz)))


def _watch(env, patch, roles):
    from sensetwin.sim.backends.newton_contact_snapshot import _rigid_solver

    solver = _rigid_solver(env.sim.physics_manager)
    rec = env._automatic_contact_recorder
    capture = rec.capture
    preview = env._preview_audio
    publish = preview.publish
    evidence = preview.evidence
    depths, history = [], []

    def snapshot(*args, **kwargs):
        capture(*args, **kwargs)
        depths.append(solver.mjw_data.contact.dist.numpy().copy())

    def record(scene):
        points = evidence.pending.contact_points
        history.append(_sample(points, depths, roles, evidence.index))
        depths.clear()
        publish(scene)

    patch.setattr(rec, "capture", snapshot)
    patch.setattr(preview, "publish", record)
    return history


def _episode(env, task, patch):
    from sensetwin.envs.sim2real_bench import harness_run as run

    env.reset(seed=42, env_ids=[0])
    ctx = run.prepare_script(env, False)
    controller = task.controller_factory(ctx)
    env.settle(8, render=bool(getattr(ctx, "tabletop_ready", False)))
    run._enable_audio(env, False)
    roles = _roles(env)
    history = _watch(env, patch, roles)
    steps = run.total_steps(task, None)
    phases = []
    failed = False
    while len(phases) < steps:
        step = len(phases)
        run.set_context(ctx, step)
        failed = run.controller_step(controller, ctx)
        if failed:
            break
        phases.append(ctx.phase)
        env.advance(render=False)
        env.drain_contact_audio()
        steps = min(steps, getattr(ctx, "episode_end_step", steps) + 1)
    cursor = env._preview_audio.evidence.cursor
    assert len(history) == len(phases) == cursor.index
    result = run.outcome(task, ctx, failed, controller)
    print("controller failed", failed, "captured intervals", len(phases))
    print("scripted outcome", result)
    print("rigid evidence", cursor.diagnostic())
    _audit(np.vstack(history), roles, cursor.steps, phases)
    assert cursor.unverified_loads == 0
    assert cursor.failure is None, cursor.failure
    assert not failed
    assert result[0]


@pytest.mark.skipif(os.getenv("SENSETWIN_A04_PROBE") != "1",
                    reason="opt in to the CUDA A04 physical audit")
def test_a04_transfer(monkeypatch):
    from sensetwin.envs.sim2real_bench import harness_env as harness
    from sensetwin.envs.sim2real_bench.aud04_spatula_scrape import (
        spatula_scrape,
    )

    configure = harness.benchmark_cfg

    def eager(*args, **kwargs):
        cfg = configure(*args, **kwargs)
        cfg.sim.physics.use_cuda_graph = False
        return cfg

    monkeypatch.setattr(harness, "benchmark_cfg", eager)
    task = spatula_scrape()
    env, _ = harness.build_env(
        task, 0, False, "xense", 640, 640, 4, 4, "PathTracing", True, "auto")
    try:
        _episode(env, task, monkeypatch)
    finally:
        env.close()


def _loads(data, x, y):
    t, a, b, _, load, _ = data.T
    forward = np.isin(a, x) & np.isin(b, y)
    reverse = np.isin(b, x) & np.isin(a, y)
    return set(t[(forward | reverse) & (load > 0)].astype(int))


def _triple(data, roles, plate):
    return (_loads(data, roles.patty, roles.blade)
            & _loads(data, roles.patty, plate)
            & _loads(data, roles.blade, plate))


def _flip(rows):
    t, a, b, _, load, nz = rows.T
    down = (load > 0) & (nz < -.5)
    for i in np.flatnonzero((load > 0) & (nz > .5)):
        prior = down & (a == a[i]) & (b == b[i]) & (t < t[i])
        if prior.any():
            return int(t[prior].max()), int(t[i])
    return None


def _plates(data, roles, at):
    for name, plate in (("source", roles.source), ("target", roles.target)):
        triple = _triple(data, roles, plate)
        print(name, "simultaneously loaded substeps", len(triple),
              "first", at(min(triple)) if triple else None)


def _audit(data, roles, steps, phases):
    def at(t):
        i, j = divmod(int(t), steps)
        return i, j, phases[i]

    _plates(data, roles, at)
    keep = np.isin(data[:, 1], roles.patty) & np.isin(data[:, 2], roles.blade)
    rows = data[keep]
    loaded = rows[rows[:, 4] > 0]
    assert len(loaded), "missing blade and patty compression"
    axial = loaded[abs(loaded[:, 5]) > .99]
    print("blade thickness mm", roles.thickness_mm,
          "max overlap / thickness", max(0., -rows[:, 3].min())
          / roles.thickness_mm)
    _deepest("all signed gaps", rows, at)
    _deepest("compressed", loaded, at)
    _deepest("near axial", axial, at)
    flip = _flip(loaded)
    print("loaded normal reversal", tuple(map(at, flip)) if flip else None)
    assert len(axial), "no axial support"
    assert axial[:, 3].min() >= -roles.thickness_mm, "deep axial overlap"
    assert flip is None, "loaded normal reversal"


def _deepest(label, rows, at):
    if len(rows):
        t, a, b, gap, load, nz = rows[rows[:, 3].argmin()]
        print(label, at(t), "shapes", int(a), int(b), "gap mm", float(gap),
              "compression N", float(load), "normal z", float(nz))


def test_probe_requires_simultaneous_compression():
    roles = Roles((1,), (2,), (3,), (4,), 0, .46)
    rows = np.array([
        [0, 2, 1, -.1, 1, -1],
        [0, 1, 3, -.1, 1, 1],
        [0, 3, 2, -.1, 0, 1],
        [1, 3, 2, -.1, 1, 1],
    ])
    assert not _triple(rows, roles, roles.source)
    rows[2, 4] = 1
    assert _triple(rows, roles, roles.source) == {0}
    assert not _triple(rows, roles, roles.target)


def test_probe_uses_solver_rows_and_patty_to_blade_normals():
    roles = Roles((1,), (2,), (3,), (4,), 0, .46)
    points = dict(
        pose_body=np.array([0]),
        body_pose_pre=np.tile([0, 0, 0, 0, 0, 0, 1], (2, 1, 1)),
        point_count=[1, 1], solver_row=np.array([1, 0]),
        shape0=np.array([2, 1]), shape1=np.array([1, 2]),
        normal_a_to_b=np.array([[0, 0, -1], [0, 0, -1]]),
        force_on_body0_world_n=np.array([[0, 0, 1], [0, 0, 1]]))
    rows = _sample(points, [[0, .0001], [-.0002, 0]], roles, 1)
    np.testing.assert_allclose(rows[:, 3], [.1, -.2])
    assert _flip(rows) == (2, 3)
    rows[1, 4] = 0
    assert _flip(rows) is None


def test_probe_distinguishes_lateral_and_axial_overlap():
    roles = Roles((1,), (2,), (3,), (4,), 0, .46)
    rows = np.array([[0, 2, 1, -.1, 1, -1], [1, 2, 1, -.8, 1, 0]])
    _audit(rows, roles, 2, ["lift"])
    rows[1, 5] = -1
    with pytest.raises(AssertionError, match="deep axial overlap"):
        _audit(rows, roles, 2, ["lift"])
    rows[1, 3] = -.1
    rows[1, 5] = 1
    with pytest.raises(AssertionError, match="loaded normal reversal"):
        _audit(rows, roles, 2, ["lift"])


def test_rejects_seed_42_lift_even_without_simultaneous_plate_load():
    # Two compressed contacts from the same preview substep. The deepest
    # gap is lateral at the heel and must not mask the axial tine overlap.
    roles = Roles((160, 161, 162), (125,), (79,), (101,), 28, .46)
    t = 458 * 32 + 9
    rows = np.array([
        [t, 125, 160, -6.314228, 5.042995, -.058749],
        [t, 125, 162, -.892337, 3.559136, -.995843],
    ])
    with pytest.raises(AssertionError, match="deep axial overlap"):
        _audit(rows, roles, 32, ["scoop_clear_rim"] * 459)

"""A03 physical inventory, common solve and expert checks."""

from types import SimpleNamespace

import newton
import numpy as np
import pytest
import warp as wp

from sensetwin.envs.sim2real_bench import aud03_fill as fill
from sensetwin.envs.sim2real_bench import aud03_motion as motion
from sensetwin.envs.sim2real_bench import aud03_sorting as task


def _model(load):
    builder = newton.ModelBuilder(gravity=fill.ORIGIN)
    builder.add_usd(fill.shell(), load_visual_shapes=False)
    assert builder.shape_count == fill.SIDES + 2
    for point in load.offsets:
        pose = wp.transform(wp.vec3(*point), wp.quat_identity())
        builder.add_usd(
            fill.particle(load), xform=pose, load_visual_shapes=False
        )
    assert builder.body_mass[0] == pytest.approx(.060)
    assert sum(builder.body_mass[1:]) == pytest.approx(.020)
    return builder.finalize(device="cpu")


@pytest.mark.parametrize("target", [1, 2])
def test_free_shell_reacts_to_fill(target):
    with wp.ScopedDevice("cpu"):
        model = _model(fill.FILLS[target])
        solver = newton.solvers.SolverMuJoCo(
            model, use_mujoco_cpu=False, use_mujoco_contacts=False
        )
        before, after = model.state(), model.state()
        before.joint_qd.numpy()[6::6] = 0.4
        newton.eval_fk(model, before.joint_q, before.joint_qd, before)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        for _ in range(80):
            pipeline.collide(before, contacts)
            solver.step(before, after, None, contacts, .001)
            before, after = after, before
        vx = before.body_qd.numpy()[:, 0]
        poses = before.body_q.numpy()
        local = fill.Rotation.from_quat(poses[0, 3:]).inv().apply(
            poses[1:, :3] - poses[0, :3]
        )
        assert fill._inside(local)
        assert vx[0] > 0.
        assert vx.mean() < .4
        momentum = model.body_mass.numpy() @ vx
        assert momentum == pytest.approx(.020 * .4, abs=1e-5)


def test_reset_and_expert(monkeypatch):
    monkeypatch.setattr(motion, "poise_ready", lambda *_: None)
    monkeypatch.setattr(motion, "top_down_franka", lambda **_: None)
    keys = set(task.entities())
    seen = set()
    for seed in range(32):
        episode = task.sample(np.random.default_rng(seed), seed % 3, seed)
        seen.add(tuple(episode.params["contents"]))
        assert set(episode.entity_poses) == keys - {
            "marker_0", "marker_1", "marker_2"
        }
        _check_episode(monkeypatch, episode)
    assert len(seen) == 6


def _check_episode(monkeypatch, episode):
    poses = episode.entity_poses

    def position(ctx, name):
        return np.array(poses[name][:3])

    def rotation(ctx, name):
        return poses[name][3:]

    monkeypatch.setattr(fill, "obj_pos", position)
    monkeypatch.setattr(fill, "obj_quat_xyzw", rotation)
    ctx = SimpleNamespace(ep_spec=episode, device="cpu", servo=None)
    steps = motion.factory(ctx).wps
    for i, target in enumerate(episode.params["contents"]):
        result = fill.evidence(ctx, i, target)
        assert result["retained"]
        local = result["local_positions_m"]
        np.testing.assert_allclose(local, fill.FILLS[target].offsets,
                                   atol=1e-12)
        classify = next(w for w in steps if w.name == f"tin_{i}_classify")
        classify.on_enter(ctx)
        assert ctx.guesses[i] == target
    _outcome(ctx, monkeypatch, position, rotation)
    poses["beads_0"] = task.pose7_from_xyzyaw(0, 0, 0)
    owner = episode.params["contents"].index(2)
    assert not fill.evidence(ctx, owner, 2)["retained"]
    assert not task.check(ctx)[0]


def _outcome(ctx, monkeypatch, position, rotation):
    monkeypatch.setattr(task, "obj_pos", position)
    monkeypatch.setattr(task, "obj_quat_xyzw", rotation)
    poses = ctx.ep_spec.entity_poses
    for i, target in enumerate(ctx.guesses):
        poses[f"tin_{i}"] = task.pose7_from_xyzyaw(
            task.ZONE_X, task.Y[target], 0
        )
    for key, _, xyz in fill.inventory(poses, ctx.guesses):
        poses[key] = task.pose7_from_xyzyaw(*xyz)
    ctx.stroke_spans = [[.03] * 4 for _ in ctx.guesses]
    assert task.check(ctx)[0]
    ctx.stroke_spans[1].pop()
    assert not task.check(ctx)[0]
    ctx.stroke_spans[1].append(.03)

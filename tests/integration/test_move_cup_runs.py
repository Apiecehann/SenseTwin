"""The task actually runs: build the scene, step the physics, latch success.

This is the test that would have caught the runtime findings recorded in `docs/02-tasks` §7c — the collection that
cannot be constructed, the world-frame drop check that terminated every environment on step 0, and the missing collision
properties that would let the cups fall through the table.

It is marked `slow` and skips itself when the machine has no CUDA device or the asset cache is not populated, because
it builds a real Newton scene and loads an 11 MB USD.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
pytest.importorskip("isaaclab")

from assets.cache import CacheStatus, verify_asset  # noqa: E402
from assets.manifest import get_spec  # noqa: E402
from control import TeleportPlaceController, ZeroController  # noqa: E402

pytestmark = pytest.mark.slow

CUP_Z_TOLERANCE = -0.01
"""A cup centre travelling below this means it fell through the table [m]."""


def _require_cuda_and_assets() -> None:
    """Skips the test unless a CUDA device and the robot asset set are available."""
    if not wp.get_cuda_devices():
        pytest.skip("needs a CUDA device")
    spec = get_spec("franka_panda")
    status, _ = verify_asset(spec)
    if status is not CacheStatus.COMPLETE:
        pytest.skip(f"asset set {spec.name} is {status.value}; run: python -m assets fetch {spec.name}")


def test_move_cup_constructs_steps_and_latches_success():
    """One environment, three physics phases: settle, hold, then succeed."""
    _require_cuda_and_assets()

    from tasks.move_cup.cfg import MoveCupCfg
    from tasks.move_cup.env import MoveCupEnv

    cfg = MoveCupCfg()
    cfg.seed = 3
    cfg.scene.num_envs = 2
    cfg.episode.length_s = 4.0
    cfg.episode_length_s = 4.0
    # The shipped default, not an override: the task config ships the CUDA graph on and the evaluation tier runs it, so
    # an integration test that forced the eager path would be testing a configuration nothing else uses. The captured
    # path is 3.0x faster and is not the same physics, so the two are not interchangeable.
    assert cfg.sim.physics.use_cuda_graph, "the task must still ship the captured path this test exercises"

    env = MoveCupEnv(cfg)
    try:
        # -- the declared interface is what the spec says it is
        assert env.action_manager.total_action_dim == 8
        assert tuple(env.observation_manager.group_obs_dim["policy"]) == (17,)
        assert tuple(env.observation_manager.group_obs_dim["privileged"]) == (16,)
        assert env.object_names == ("cup_yellow", "cup_green", "cup_blue")

        # -- the contact sensor built on the Newton path, and it senses the two jaws
        sensor = env.scene["contact"]
        assert type(sensor).__module__.startswith("isaaclab_newton"), (
            f"the scene built {type(sensor).__module__}.{type(sensor).__name__}, not the Newton contact sensor"
        )
        forces = env.contact_force_warps()
        assert tuple(forces.shape) == (env.num_envs, 2), "one net force channel per jaw"
        assert all(
            float(magnitude) < 1e-6
            for magnitude in wp.to_torch(forces).reshape(-1, 3).norm(dim=-1)
        ), "the jaws start in mid-air, so they must report no contact"

        # -- neutral actions: the cups rest on the table instead of falling through it
        zero = ZeroController()
        for _ in range(3):
            env.step(zero.act(env))
        assert env.drain_episodes() == [], "a neutral controller must not end an episode in three steps"
        for name in env.object_names:
            pose = wp.to_torch(env.scene[name].data.body_link_pose_w.warp).reshape(env.num_envs, -1)
            assert float(pose[:, 2].min()) > CUP_Z_TOLERANCE, f"{name} fell through the table"

        # -- the friction the asset layer configures is in the *solver*, not just in the USD
        # This is the assertion that would have caught a whole round of misdiagnosis: `SimulationCfg.physics_material`
        # is the field the reference task uses and the Newton path ignores, and Newton's own default is 1.0, so
        # "friction did not help" could be read off a run in which friction had never been changed.
        from deps import NewtonManager
        from tasks.move_cup.assets import CONTACT_FRICTION

        model = NewtonManager.get_model()
        labels = list(model.shape_label)
        friction = model.shape_material_mu.numpy()
        carrying = {group: [] for group in ("cup", "table")}
        for label, value in zip(labels, friction, strict=True):
            for group, token in (("cup", "Cup_"), ("table", "Table")):
                if token in label:
                    carrying[group].append(float(value))
        assert len(carrying["cup"]) >= len(env.object_names), f"no cup shapes found in {labels}"
        assert carrying["table"], f"no table shape found in {labels}"
        for group, values in carrying.items():
            assert all(abs(value - CONTACT_FRICTION) < 1e-6 for value in values), (
                f"{group} friction is {values}, not {CONTACT_FRICTION}: "
                "the material did not reach the solver"
            )

        # -- the success path: force the predicate, and the hold latch must fire
        teleport = TeleportPlaceController()
        records: list[dict] = []
        for _ in range(110):
            env.step(teleport.act(env))
            records.extend(env.drain_episodes())
            if len(records) >= env.num_envs:
                break

        assert len(records) == env.num_envs, f"only {len(records)} of {env.num_envs} episodes finished"
        for record in records:
            assert record["success"] is True
            assert record["first_success_step"] > 0
            assert record["terminated"] is True, "success should terminate, not time out"
            assert record["total_return"] > 0.0

        # -- the spec manifest is a JSON object, not a JSON-encoded string (the run dir persists it verbatim)
        import json

        manifest = json.loads(env.spec.manifest_json())
        assert isinstance(manifest, dict)
        assert manifest["task_id"] == cfg.meta.task_id
        assert manifest["observations"]["groups"][0]["dim"] == 17
        assert env.spec.spec_hash()
    finally:
        env.close()

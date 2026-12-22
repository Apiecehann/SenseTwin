"""Unobserved audio events must not become policy scores."""

from types import SimpleNamespace

import pytest
import torch

from sensetwin.envs.sim2real_bench.aud01_liquid import Volumes
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.benchmark_state import EpisodeState
from sensetwin.envs.sim2real_bench.sim26_tasks_audio import (
    task_aud_01_blind_pouring_sim26,
    task_aud_02_pill_counting,
)


def _policy_env(task):
    env = BenchmarkEnv.__new__(BenchmarkEnv)
    env.task = task
    env.num_envs = 1
    env.device = "cpu"
    env.sim = env.servo = None
    env.scene = {}
    env.cfg = SimpleNamespace(sim=SimpleNamespace(dt=0.01), decimation=1)
    env.pair_monitors = {}
    env.pad_monitors = {}
    env.variant_id = 0
    env.action_manager = SimpleNamespace(total_action_dim=8)
    env._episodes = [EpisodeState(*env._episode_state(0, env._sample(0)))]
    env._apply_targets = lambda targets: None
    env.advance = lambda **kwargs: None
    return env


@pytest.mark.parametrize(("factory", "events"), [
    (task_aud_01_blind_pouring_sim26, "continuum_water"),
    (task_aud_02_pill_counting, "unpacked"),
])
def test_missing_events_abort_first_policy_score(factory, events):
    env = _policy_env(factory())
    ctx = env.context(0)
    assert ctx.on_post_physics is None
    assert ctx.on_contact_substep is None
    with pytest.raises(RuntimeError, match=f"{env.task.task_id}.*{events}"):
        env.step(torch.zeros(1, 8))
    assert env.drain_episodes() == []
    assert env._episodes[0].active
    assert events not in vars(ctx)


def test_observed_empty_cup_still_reaches_volume_predicate():
    env = _policy_env(task_aud_01_blind_pouring_sim26())
    ctx = env.context(0)
    ctx.continuum_water = SimpleNamespace(
        initial=Volumes(0., 40., 0., 0.),
        latest=Volumes(.01, 40., 0., 0.),
    )
    ctx.phase_start_s = {}
    ctx.pinch_loads = []
    ctx.turn = ctx.release_up = None
    ctx.rim_clearance = float("inf")
    ctx.phase_frames = {}
    pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]])
    data = SimpleNamespace(root_link_pose_w=SimpleNamespace(torch=pose))
    ctx.scene["kettle"] = SimpleNamespace(data=data)
    success, metrics = env.check_episode(0)
    assert not success
    assert metrics["retained_ml"] == 0
    assert metrics["phase_start_s"] == {}

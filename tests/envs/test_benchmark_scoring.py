"""World-local observations through policy and scripted control."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sensetwin.envs.sim2real_bench import score_tac
from sensetwin.envs.sim2real_bench import strict_audio
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.benchmark_scoring import Tracker, outcome
from sensetwin.envs.sim2real_bench.collector_runtime import _controller_step
from sensetwin.envs.sim2real_bench.harness_run import controller_step


class _History(Tracker):
    def __init__(self):
        self.log = []

    def before(self, ctx):
        self.log.append(("start", ctx.step_idx, ctx.time_s))

    def contact(self, ctx, time_s):
        self.log.append(("contact", time_s, ctx.pair_forces["load"]))

    def after(self, ctx):
        self.log.append(("end", ctx.max_finger_force))

    def result(self, ctx):
        return ctx.env_id == 0, {"observations": len(self.log)}


def _env(monkeypatch):
    monkeypatch.setattr(score_tac, "make_tracker", lambda ctx: _History())
    env = object.__new__(BenchmarkEnv)
    env.sim = env.servo = env.scene = Mock()
    env.task = SimpleNamespace(task_id="tac_test", sample_episode=None)
    env.cfg = SimpleNamespace(
        sim=SimpleNamespace(dt=0.25),
        benchmark_batch_normal_forces=False,
        decimation=2,
    )
    env.num_envs = 2
    env.variant_id = 0
    env.device = "cpu"
    env.pair_monitors = {"load": Mock()}
    env.pad_monitors = {"pad": Mock()}
    env.pair_monitors["load"].read.return_value = torch.tensor([1., 2.])
    env.pad_monitors["pad"].read.return_value = torch.tensor([3., 4.])
    env._last_pair_forces = {"load": torch.zeros(2)}
    env._last_pad_forces = {"pad": torch.zeros(2)}
    env._episodes = [None, None]
    env._finish_reset = Mock()
    env.reset()
    env.action_manager = SimpleNamespace(total_action_dim=1)
    return env


def test_policy_latch_and_partial_reset(monkeypatch):
    env = _env(monkeypatch)
    env.settle()
    first, second = env.context(0), env.context(1)
    assert "_tracker" not in vars(first)
    env._apply_targets = lambda _: first._tracker.log.append("action")
    env.step(torch.zeros(2, 1))
    assert first._tracker.log == [
        ("start", 0, 0.), "action", ("contact", .25, 1.),
        ("contact", .5, 1.), ("end", 3.),
    ]
    assert env.drain_episodes()[0]["metrics"] == {"observations": 5}
    env._apply_targets = Mock()
    env.step(torch.zeros(2, 1))
    assert len(first._tracker.log) == 5
    assert second._tracker.log[4:] == [
        ("start", 1, .5), ("contact", .75, 2.),
        ("contact", 1., 2.), ("end", 4.),
    ]
    env.reset(env_ids=[0])
    env.advance()
    assert env.context(0)._tracker.log[0] == ("start", 0, 0.)
    assert env.context(0)._tracker is not first._tracker
    assert second._tracker.log[8] == ("start", 2, 1.)


@pytest.mark.parametrize("run", [_controller_step, controller_step])
def test_scripted_observation_order(monkeypatch, run):
    env = _env(monkeypatch)
    ctx = env.context(0)
    ctx.scripted = True
    ctx.step_idx, ctx.time_s = 7, 3.5
    controller = SimpleNamespace(step=lambda c: c._tracker.log.append("act"))
    ctx.on_contact_substep = lambda c, t: c._tracker.log.append(t)
    ctx.on_post_physics = lambda c: c._tracker.log.append("post")
    assert not run(controller, ctx)
    env.advance()
    assert ctx._tracker.log == [
        ("start", 7, 3.5), "act", ("contact", 3.75, 1.), 3.75,
        ("contact", 4., 1.), 4., "post", ("end", 3.),
    ]
    assert outcome(env.task, ctx, False, controller) == env.check_episode(0)


def test_strict_publication_retry_completes_original_control(monkeypatch):
    env = _env(monkeypatch)
    ctx = env.context(0)
    ctx.scripted = True
    ctx.on_post_physics = lambda c: c._tracker.log.append("post")
    receiver = object.__new__(strict_audio.Receiver)
    env._preview_audio = receiver
    receiver.commit = Mock(side_effect=RuntimeError("publication"))
    with pytest.raises(RuntimeError, match="publication"):
        env.advance()
    assert ctx._tracker.log[-1] == "post"
    assert env.sim.step.call_count == 2
    receiver.commit.side_effect = lambda _: ctx._tracker.log.append("audio")
    env.advance()
    assert ctx._tracker.log[-3:] == ["post", "audio", ("end", 3.)]
    assert env.sim.step.call_count == 2

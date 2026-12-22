"""Compare evaluation resets with the individual Bench reference."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from scripts.eval_rollout import EvaluationRun, EvaluationWave
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec
from sensetwin.runtime.trial_reset import reset_evaluation_wave, reset_trials
from sensetwin.sensors.vision.camera_sample_state import _CACHE


class Asset:
    def __init__(self):
        self.position = torch.full((4, 1), -1.0)
        self.velocity = torch.ones(4, 1)
        self.root = torch.zeros(4, 7)
        self.speed = torch.ones(4, 6)
        self.data = NS(
            default_joint_pos=NS(torch=torch.zeros(4, 1)),
            default_joint_vel=NS(torch=torch.zeros(4, 1)),
            joint_pos_target=NS(torch=self.position.clone()),
            joint_pos_limits=NS(torch=torch.tensor([[[-2, 2]]] * 4)),
            default_root_state=NS(torch=self.root.clone()),
        )

    def write_joint_position_to_sim_index(self, position, env_ids):
        self.position[env_ids] = position

    def write_joint_velocity_to_sim_index(self, velocity, env_ids):
        self.velocity[env_ids] = velocity

    def set_joint_position_target(self, target):
        self.data.joint_pos_target.torch = target

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.root[env_ids] = root_pose

    def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
        self.speed[env_ids] = root_velocity


class Scene(dict):
    benchmark_entity_names = ("item",)
    env_origins = torch.arange(12).reshape(4, 3).float()

    def __init__(self):
        self.frames = np.arange(4)
        self.traces = []
        camera = NS()
        setattr(camera, _CACHE, {"frames": self.frames})
        super().__init__(
            camera_scene=camera,
            audio_mic=NS(
                reset_traces=lambda env_mask=None: self.traces.clear(),
                set_trace_intent=Mock(),
            ),
            robot=Asset(),
            item=Asset(),
        )
        self.writes = 0
        self.updates = []

    def write_data_to_sim(self):
        self.writes += 1

    def update(self, dt):
        self.updates.append(dt)


def sample(rng, variant, seed):
    return EpisodeSpec(
        seed=seed,
        variant_id=variant,
        robot_joint_noise={"robot": [float(torch.rand(()))]},
        entity_poses={"item": (rng.random(), 0, 0, 0, 0, 0, 1)},
    )


def setup():
    env = BenchmarkEnv.__new__(BenchmarkEnv)
    env.scene = Scene()
    env.sim = NS(forward=Mock())
    env.cfg = NS(
        scene=NS(num_envs=4),
        sim=NS(dt=0.01),
        decimation=2,
        sensors=NS(views=("scene",), audio_observe=("mic",)),
    )
    env.device = "cpu"
    env.task = NS(robot_mode="franka_robotiq", sample_episode=sample)
    env.servo = NS(arm_ids=[0])
    env.pair_monitors = {}
    env.pad_monitors = {}
    env.variant_id = 2
    env.num_envs = 4
    env._episodes = [None] * 4
    return NS(
        args=NS(seed=19, episodes=6),
        env=env,
        cfg=env.cfg,
        controller=NS(reset=Mock()),
    )


def compare(env, ref):
    robot = env.scene["robot"]
    other = ref.scene["robot"]
    assert torch.equal(robot.position, other.position)
    assert torch.equal(robot.velocity, other.velocity)
    assert torch.equal(
        robot.data.joint_pos_target.torch, other.data.joint_pos_target.torch
    )
    assert torch.equal(env.scene["item"].root, ref.scene["item"].root)
    assert torch.equal(env.scene["item"].speed, ref.scene["item"].speed)
    assert [s.spec for s in env._episodes] == [s.spec for s in ref._episodes]
    assert env.scene.frames.tolist() == ref.scene.frames.tolist()
    assert env.scene.traces == ref.scene.traces == []


def test_wave_and_tail():
    run = EvaluationRun(setup())
    env = run.setup.env
    ref = setup().env
    for pairs in (((3, 0), (2, 1), (1, 2), (0, 3)), ((0, 4), (1, 5))):
        reset_trials(ref, pairs, seed_of=run.trial_plan.seed_of)
        expected = torch.get_rng_state()
        wave = EvaluationWave(run.setup, run, pairs)
        wave._reset()
        assert torch.equal(torch.get_rng_state(), expected)
        compare(env, ref)
        assert env.drain_episodes() == []
        assert not env._episodes[0].steps
        assert env._episodes[0].context.env_id == 0
        assert env._episodes[0].context.custom_events == []
        if len(pairs) == 4:
            dirty(env)
            dirty(ref)
    assert env._episodes[2].steps == 42
    assert env._episodes[2].context.custom_events == ["old"]
    assert env.scene.frames.tolist() == [-1, -1, 7, 7]
    assert env.scene.writes == env.sim.forward.call_count == 2
    assert env.scene.updates == [0.0, 0.0]
    assert ref.scene.writes == ref.sim.forward.call_count == 6
    assert run.setup.controller.reset.call_count == 2
    intent = env.scene["audio_mic"].set_trace_intent
    assert intent.call_args_list == [call(False), call(False)]
    ref.scene["audio_mic"].set_trace_intent.assert_not_called()


def dirty(env):
    env.scene.frames[:] = 7
    env.scene.traces.append("old")
    env.scene["item"].speed.fill_(2)
    env.scene["robot"].velocity.fill_(2)
    for state in env._episodes:
        state.steps = 42
        state.event = {"old": True}
        state.context.custom_events.append("old")


def test_fallback_and_no_retry():
    calls = []
    env = NS(reset=lambda **kwargs: calls.append(kwargs))
    assignments = {2: (0, 19), 1: (1, 20)}
    reset_evaluation_wave(env, assignments)
    assert calls == [
        {"seed": 19, "env_ids": [2]},
        {"seed": 20, "env_ids": [1]},
    ]
    assert torch.initial_seed() == 20
    bench = setup().env
    bench.sim.forward.side_effect = RuntimeError("bad forward")
    with pytest.raises(RuntimeError, match="bad forward"):
        reset_evaluation_wave(bench, assignments)
    assert bench.scene.writes == 1
    assert bench._episodes[1].spec.seed == 20


def test_overridden_reset_precedes_inherited_batch():
    class CustomBench(BenchmarkEnv):
        def reset(self, **kwargs):
            self.calls.append(kwargs)

    env = CustomBench.__new__(CustomBench)
    env.calls = []
    reset_evaluation_wave(env, {3: (0, 80), 2: (1, 81)})
    assert env.calls == [
        {"seed": 80, "env_ids": [3]},
        {"seed": 81, "env_ids": [2]},
    ]


def test_instance_reset_precedes_inherited_batch():
    env = setup().env
    env.reset = Mock()
    reset_evaluation_wave(env, {2: (1, 81)})
    env.reset.assert_called_once_with(seed=81, env_ids=[2])
    assert env.scene.writes == 0


def test_partial_reset_restores_prop_joints():
    env = setup().env
    item = env.scene["item"]
    item.data.default_joint_pos.torch[:, 0] = torch.arange(4)
    item.data.default_joint_vel.torch[:, 0] = 0.25
    env.reset_seeded_batch(((3, 11), (1, 12)))
    assert item.position[:, 0].tolist() == [-1, 1, -1, 3]
    assert item.velocity[:, 0].tolist() == [1, 0.25, 1, 0.25]
    assert torch.equal(item.data.joint_pos_target.torch, item.position)

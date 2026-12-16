"""Contracts of the native batched Sim2Real Bench environment."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts.eval_scene import _configure_benchmark
from sensetwin.envs.registry import (
    load_cfg,
    load_env,
    register_all,
    task_ids,
)
from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench.benchmark_config import (
    BenchmarkEnvCfg,
    benchmark_cfg,
)
from sensetwin.envs.sim2real_bench.benchmark_env import (
    BenchTaskContext,
    BenchmarkEnv,
)
from sensetwin.envs.sim2real_bench.benchmark_scene import (
    _tactile_type as scene_tactile_type,
)
from sensetwin.envs.sim2real_bench.benchmark_state import EpisodeState
from sensetwin.envs.sim2real_bench.benchmark_surfaces import (
    benchmark_spec,
)
from sensetwin.envs.sim2real_bench.collector import _variant_plan
from sensetwin.envs.sim2real_bench.collector_schema import (
    episode_meta,
    manifest,
)
from sensetwin.envs.sim2real_bench.harness_state import (
    PreviewState,
    report as preview_report,
)
from sensetwin.envs.sim2real_bench.randomization import EpisodeSpec


def _fixture(robot, modality):
    from sensetwin.envs.sim2real_bench.harness_assets import BenchTaskDef, TaskAudioMeta

    return BenchTaskDef(
        task_id="fixture", robot_mode=robot, modality=modality, title_en="fixture",
        title_zh="fixture", duration_s=15.0, build_entities=dict, controller_factory=None,
        check_success=None, audio_meta=TaskAudioMeta(),
    )


def test_all_bench_tasks_are_registered_and_configured() -> None:
    tasks = all_tasks()
    ids = set(task_ids())
    assert len(tasks) == 26
    assert set(tasks) <= ids
    assert not set(tasks).intersection(register_all())
    for name, task in tasks.items():
        assert load_cfg(name)() == task
        with pytest.raises(ValueError, match="scripts/bench.py"):
            load_env(name)


def test_franka_spec_preserves_collected_order() -> None:
    task = _fixture("franka_robotiq", "tactile")
    cfg = benchmark_cfg(task, num_envs=4)
    spec = benchmark_spec(
        task,
        cfg,
        state_dim=22,
        action_dim=8,
    )
    assert spec.observations.group("policy").dim == 22
    assert spec.observations.camera().terms == ("scene", "wrist")
    assert spec.action.arm_dim == 7
    assert spec.action.dim == 8


def test_aloha_spec_and_context_defaults() -> None:
    task = _fixture("aloha_bimanual", "geometric")
    cfg = benchmark_cfg(task, num_envs=2)
    spec = benchmark_spec(
        task,
        cfg,
        state_dim=40,
        action_dim=14,
    )
    assert spec.action.arm_dim == 6
    assert spec.action.dim == 14
    context = BenchTaskContext(phase="idle")
    assert context.snapped_click == 0.0


def test_camera_flags_and_variant_reach_bench_config() -> None:
    task = _fixture("franka_robotiq", "geometric")
    cfg = benchmark_cfg(
        task,
        variant_id=2,
        include_wrist=False,
        dual_wrist=True,
    )
    assert cfg.sensors.observe == ("scene",)
    assert cfg.benchmark_variant_id == 2
    dual = benchmark_cfg(
        _fixture("aloha_bimanual", "tactile"),
        dual_wrist=True,
    )
    assert dual.sensors.observe == (
        "scene",
        "wrist_left",
        "wrist_right",
    )


def test_tactile_capture_settings_reach_bench_config() -> None:
    task = _fixture("franka_robotiq", "geometric")
    cfg = benchmark_cfg(
        task,
        tactile_enabled=True,
        tactile_res=96,
    )
    assert cfg.benchmark_tactile_enabled is True
    assert cfg.benchmark_tactile_res == 96


def test_tactile_defaults_to_task_modality() -> None:
    tactile = benchmark_cfg(_fixture("franka_robotiq", "tactile"))
    geometry = benchmark_cfg(_fixture("franka_robotiq", "geometric"))
    assert tactile.benchmark_tactile_enabled is None
    assert geometry.benchmark_tactile_enabled is None


def test_tactile_type_none_uses_stock_gripper_and_disables_tactile() -> None:
    franka_task = _fixture("franka_robotiq", "tactile")
    aloha_task = _fixture("aloha_bimanual", "tactile")

    franka_cfg = benchmark_cfg(
        franka_task,
        tactile_type="none",
        tactile_enabled=True,
    )
    aloha_cfg = benchmark_cfg(aloha_task, tactile_type="none")

    assert franka_cfg.robot == "franka_robotiq"
    assert franka_cfg.benchmark_tactile_enabled is False
    assert scene_tactile_type(franka_cfg) == "none"

    assert aloha_cfg.robot == "aloha_vx300s"
    assert aloha_cfg.benchmark_tactile_enabled is False
    assert scene_tactile_type(aloha_cfg) == "none"

    xense_cfg = benchmark_cfg(franka_task, tactile_type="xense")
    assert xense_cfg.robot == "franka_robotiq_xense"
    assert scene_tactile_type(xense_cfg) == "xense"

    env = object.__new__(BenchmarkEnv)
    env.cfg = franka_cfg
    env.task = franka_task
    assert env._tactile_type() == "none"
    assert env._make_visual_tactile() is None

    with pytest.raises(ValueError, match="Unsupported tactile_type"):
        benchmark_cfg(franka_task, tactile_type="unknown")


def test_tactile_type_none_metadata_cli_and_eval_config() -> None:
    franka_task = _fixture("franka_robotiq", "tactile")
    aloha_task = _fixture("aloha_bimanual", "tactile")

    franka_manifest = manifest(franka_task, "none", 22, 8, 1)
    assert franka_manifest["robot"]["name"] == "franka_robotiq"
    assert franka_manifest["source"]["robot"] == "franka_robotiq"

    aloha_manifest = manifest(aloha_task, "none", 40, 14, 1)
    assert aloha_manifest["robot"]["name"] == "aloha_vx300s"

    meta = episode_meta(
        0,
        franka_task,
        "none",
        10,
        30,
        {},
        EpisodeSpec(seed=1),
        0,
    )
    assert meta["tactile_type"] == "none"

    state = PreviewState(
        writer=None,
        total_steps=10,
        tactile_type="none",
    )
    rep = preview_report(
        franka_task,
        {"success": True, "metrics": {}, "state": state},
        tactile_type="none",
    )
    assert rep["tactile_hardware"] == "Stock"
    assert rep["tactile_type"] == "none"

    base_cfg = benchmark_cfg(franka_task)
    eval_args = SimpleNamespace(
        renderer="ovrtx",
        width=160,
        height=120,
        robot="franka_robotiq",
        device="cuda:0",
        no_wrist=False,
        no_tactile=False,
    )
    eval_cfg = _configure_benchmark(eval_args, base_cfg, 1)
    assert eval_cfg.robot == "franka_robotiq"
    assert eval_cfg.benchmark_tactile_enabled is False

    eval_args_flag = SimpleNamespace(
        renderer="ovrtx",
        width=160,
        height=120,
        robot="franka_robotiq_xense",
        device="cuda:0",
        no_wrist=False,
        no_tactile=True,
    )
    eval_cfg_flag = _configure_benchmark(eval_args_flag, base_cfg, 1)
    assert eval_cfg_flag.robot == "franka_robotiq"
    assert eval_cfg_flag.benchmark_tactile_enabled is False


def test_sampling_uses_the_configured_variant() -> None:
    env = object.__new__(BenchmarkEnv)
    env.variant_id = 4
    env.task = SimpleNamespace(
        sample_episode=lambda rng, variant, seed: EpisodeSpec(
            seed=seed,
            variant_id=variant,
        )
    )
    state = env._sample(17)
    assert state.seed == 17
    assert state.variant_id == 4


def test_partial_reset_only_rewrites_requested_episode() -> None:
    env = object.__new__(BenchmarkEnv)
    env.num_envs = 2
    env.device = torch.device("cpu")
    env.variant_id = 0
    env.task = SimpleNamespace(sample_episode=None)
    env._episodes = [
        EpisodeState(EpisodeSpec(seed=1), object()),
        EpisodeState(EpisodeSpec(seed=2), object()),
    ]
    env._episode_state = lambda env_id, spec=None: (spec, {"env": env_id})
    calls = []
    env._write_reset = lambda ids: calls.append(("write", ids.tolist()))
    env._simulate_reset = lambda: calls.append(("forward",))
    env._reset_sensors = lambda ids: calls.append(("sensors", ids.tolist()))
    env.reset(seed=55, env_ids=[1])
    assert env._episodes[0].spec.seed == 1
    assert env._episodes[1].spec.seed == 55
    assert calls == [("write", [1]), ("forward",), ("sensors", [1])]


def test_success_is_drained_once() -> None:
    env = object.__new__(BenchmarkEnv)
    env._episodes = [
        EpisodeState(EpisodeSpec(seed=3), object()),
    ]
    env.check_episode = lambda env_id: (True, {"ok": env_id})
    env._finish_successes(torch.zeros(1))
    first = env.drain_episodes()
    second = env.drain_episodes()
    assert len(first) == 1
    assert first[0]["success"] is True
    assert second == []


def test_franka_batch_targets_keep_each_env_row() -> None:
    env = object.__new__(BenchmarkEnv)
    env.task = SimpleNamespace(robot_mode="franka_robotiq")
    env.num_envs = 2
    env.device = torch.device("cpu")
    env.servo = SimpleNamespace(
        arm_ids=[1, 2, 3, 4, 5, 6, 7],
        driver_ids=[8],
        spring_ids=[9],
        coupler_ids=[10],
        follower_ids=[11],
    )
    robot = _Robot(12)
    env.scene = {"robot": robot}
    targets = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    env._apply_franka_targets(targets)
    assert torch.equal(robot.target[0, 1:8], targets[0, :7])
    assert torch.equal(robot.target[1, 1:8], targets[1, :7])
    assert robot.target[0, 8] == targets[0, 7]
    assert robot.target[1, 10] == -targets[1, 7]


def test_collector_action_read_keeps_franka_width() -> None:
    env = object.__new__(BenchmarkEnv)
    env.task = SimpleNamespace(robot_mode="franka_robotiq")
    env.servo = SimpleNamespace(
        arm_ids=list(range(7)),
        driver_ids=[8, 9],
    )
    robot = _Robot(12)
    env.scene = {"robot": robot}
    env.read_state = lambda: torch.zeros((1, 22))
    state, action = env.read_state_action(0)
    assert state.shape == (22,)
    assert action.shape == (8,)


def test_collection_variant_plan_balances_in_order() -> None:
    task = SimpleNamespace(num_variants=3)
    assert _variant_plan(task, 5, None) == {0: 2, 1: 2, 2: 1}


def test_aloha_batch_targets_keep_left_and_right_rows() -> None:
    env = object.__new__(BenchmarkEnv)
    env.task = SimpleNamespace(robot_mode="aloha_bimanual")
    env.num_envs = 2
    env.device = torch.device("cpu")
    left = _Robot(7)
    right = _Robot(7)
    env.scene = {"robot_left": left, "robot_right": right}
    env.servo = SimpleNamespace(
        left=SimpleNamespace(
            arm_ids=[0, 1, 2, 3, 4, 5],
            finger_ids=[6],
        ),
        right=SimpleNamespace(
            arm_ids=[0, 1, 2, 3, 4, 5],
            finger_ids=[6],
        ),
    )
    targets = torch.arange(28, dtype=torch.float32).reshape(2, 14)
    env._apply_aloha_targets(targets)
    assert torch.equal(left.target, targets[:, :7])
    assert torch.equal(right.target, targets[:, 7:])


class _Robot:
    def __init__(self, joints: int) -> None:
        tensor = torch.zeros((2, joints))
        self.data = SimpleNamespace(
            joint_pos=SimpleNamespace(torch=tensor),
            joint_pos_target=SimpleNamespace(torch=tensor),
        )
        self.target = tensor.clone()

    def set_joint_position_target(self, target):
        self.target = target

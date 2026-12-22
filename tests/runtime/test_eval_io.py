"""Evaluation I/O and trial accounting at the runtime boundary."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from scripts import eval_setup
from scripts.eval_args import build_parser
from scripts.eval_provenance import evaluation_checkpoint
from scripts.eval_rollout import (
    EvaluationRun,
    EvaluationWave,
    _allocate_batch,
)
from scripts.video_export import _write_frames
from sensetwin.envs import registry
from sensetwin.learning import policies
from sensetwin.learning.policies import checkpoint
from sensetwin.sensors.vision import camera


@pytest.fixture
def local(monkeypatch, tmp_path):
    args = build_parser().parse_args(["--checkpoint", "model.pt"])
    args.out = tmp_path
    args.device = "cpu"
    cfg = NS(sim=NS(dt=0.02), decimation=1)
    observations = NS(camera=lambda: NS(terms=("scene",)))
    spec = NS(observations=observations, spec_hash=lambda: "abc")
    env = NS(spec=spec, close=Mock())
    configure = Mock(return_value=cfg)
    monkeypatch.setattr(registry, "register_all", Mock())
    monkeypatch.setattr(registry, "load_env", lambda _: lambda cfg: env)
    monkeypatch.setattr(eval_setup, "configure_task", configure)
    monkeypatch.setattr(policies, "ModelController", Mock())
    return args, configure, env


@pytest.mark.parametrize("source", [{}, {"robot": "franka_panda"}])
def test_single_payload(monkeypatch, local, source):
    args, configure, _ = local
    payload = {"dataset": {"source": source}} if source else {}
    read = Mock(return_value=payload)
    model = NS(chunk_size=2, groups=(), sensors=Mock())
    model.sensors.encoder_summary.return_value = []
    build = Mock(return_value=model)
    monkeypatch.setattr(policies, "load_checkpoint", read)
    monkeypatch.setattr(checkpoint, "load_policy_from_payload", build)

    setup = eval_setup.prepare_evaluation(args)

    read.assert_called_once_with(args.checkpoint)
    assert configure.call_args.args[2] == source
    assert setup.model is model
    assert build.call_args.args[0] is payload
    build.assert_called_once_with(
        payload, device="cpu", spec_hash="abc", cameras=("scene",)
    )


def test_mismatch_closes_environment(monkeypatch, local):
    args, _, env = local
    payload = {"identity": {"spec_hash": "other"}}
    monkeypatch.setattr(policies, "load_checkpoint", lambda _: payload)
    with pytest.raises(checkpoint.CheckpointMismatch, match="spec_hash"):
        eval_setup.prepare_evaluation(args)
    env.close.assert_called_once()


def test_remote_skips_checkpoint(monkeypatch):
    read = Mock()
    monkeypatch.setattr(policies, "load_checkpoint", read)
    args = build_parser().parse_args(["--policy-config", "remote.yaml"])
    assert evaluation_checkpoint(args) == (None, {})
    read.assert_not_called()


def test_provenance_error(tmp_path):
    args = NS(checkpoint=tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="could not read checkpoint"):
        evaluation_checkpoint(args)


@pytest.fixture
def wave():
    args = NS(seed=7, episodes=3, max_steps=3)
    cfg = NS(scene=NS(num_envs=3))
    env = NS(scene={camera.camera_entity_name("scene"): object()})
    setup = NS(args=args, cfg=cfg, env=env)
    state = EvaluationRun(setup)
    pairs = state.trial_plan.assign(num_envs=3, running={}, barrier=True)
    return EvaluationWave(setup, state, pairs)


def test_owned_first_rgb(monkeypatch, wave):
    pixels = torch.arange(48, dtype=torch.uint8).reshape(2, 2, 3, 4)
    frame = Mock(return_value=pixels[..., :3])
    monkeypatch.setattr(camera, "frame_rgb", frame)
    expected = pixels[0, ..., :3].numpy().copy()
    wave._capture(0)
    pixels.zero_()
    wave.active[0] = False
    wave._capture(1)
    frame.assert_called_once()
    (snapshot,) = wave.state.rollout_frames
    np.testing.assert_array_equal(snapshot, expected)
    assert snapshot.flags.c_contiguous


@pytest.mark.parametrize("array", [np.asarray, torch.tensor])
def test_reported_fallback_and_timeout_returns(wave, array):
    rewards = array([[1.0], [-0.25], [16777216.0]])
    wave._update_reward(None, None, (None, rewards), 0)
    wave._finish_episode({"env_id": 0, "total_return": 9}, 0)
    wave._update_reward(None, None, (None, array([2, 1, 1])), 1)
    wave._finish_episode({"env_id": 1}, 1)
    values = array([0, 0, -16777216])
    wave._update_reward(None, None, (None, values), 2)
    wave._report_timeouts()
    assert [row["return"] for row in wave.state.trials] == [9, 0.75, 1]


def test_video_byte_order():
    frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    stream = Mock()
    _write_frames(stream, [frame, frame[:, ::-1].astype(float)])
    first, second = [call.args[0] for call in stream.write.call_args_list]
    assert isinstance(first, memoryview)
    assert first.obj is frame
    assert bytes(first) == frame.tobytes()
    assert bytes(second) == frame[:, ::-1].tobytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_rewards_stay_on_device_until_report(wave):
    rewards = torch.tensor([0.5, 2, 16777216], device="cuda")
    wave._update_reward(None, None, (None, rewards), 0)
    wave._finish_episode({"env_id": 0, "total_return": 7}, 0)
    rewards.fill_(1)
    wave._update_reward(None, None, (None, rewards), 1)
    wave._finish_episode({"env_id": 1}, 1)
    rewards.fill_(-16777216)
    wave._update_reward(None, None, (None, rewards), 2)
    assert wave.device_returns.is_cuda
    assert wave.returns == [0, 0, 0]
    wave._report_timeouts()
    assert [row["return"] for row in wave.state.trials] == [7, 3, 1]


def test_batch_memory_limit_and_allocation_failure():
    rgb = Mock(shape=(1200, 1800, 3))
    rgb.numel.return_value = 1200 * 1800 * 3
    assert _allocate_batch(rgb) == ()
    rgb.new_empty.assert_not_called()
    rgb.shape = (300, 400, 3)
    rgb.numel.return_value = 300 * 400 * 3
    rgb.new_empty.side_effect = torch.cuda.OutOfMemoryError()
    assert _allocate_batch(rgb) == ()
    rgb.new_empty.side_effect = RuntimeError("transfer failed")
    with pytest.raises(RuntimeError, match="transfer failed"):
        _allocate_batch(rgb)


@pytest.fixture
def cuda_wave(monkeypatch, wave):
    pixels = torch.zeros((3, 2, 5, 4), device="cuda", dtype=torch.uint8)
    monkeypatch.setattr(camera, "frame_rgb", lambda _: pixels[..., :3])
    monkeypatch.setattr(EvaluationWave, "_reset", lambda _: None)
    wave.setup.controller = NS(act=lambda _: None)
    wave.setup.env.drain_episodes = lambda: ()
    return pixels, wave


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_rollout_tail_and_order(cuda_wave):
    pixels, wave = cuda_wave

    def advance(_action):
        pixels[0].add_(1)
        return None, [0, 0, 0]

    wave.setup.args.max_steps = 19
    wave.setup.env.step = advance
    wave.run()
    assert len(wave.frame_batch) == 8
    assert len(wave.state.rollout_frames) == 19
    for index, frame in enumerate(wave.state.rollout_frames):
        assert frame.flags.c_contiguous
        np.testing.assert_array_equal(frame, index)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_rollout_closes_after_error(cuda_wave):
    pixels, wave = cuda_wave
    pixels.fill_(17)
    wave.setup.env.step = Mock(side_effect=RuntimeError("step failed"))
    with pytest.raises(RuntimeError, match="step failed"):
        wave.run()
    pixels.zero_()
    (snapshot,) = wave.state.rollout_frames
    np.testing.assert_array_equal(snapshot, 17)

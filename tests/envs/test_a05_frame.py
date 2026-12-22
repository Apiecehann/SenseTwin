"""Compare live and observation-deadline A05 evidence across a reversal."""

from functools import cache
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sensetwin.envs.sim2real_bench import strict_audio
from sensetwin.envs.sim2real_bench.aud05_sensing import ORIGIN, node_frame
from sensetwin.envs.sim2real_bench.aud05_strings import bind_strings
from tests.envs.test_a05_strings import context, tuning
from tests.envs.test_benchmark_strict_audio import environment
from tests.envs.test_empirical_a05 import model


def scene(device):
    ctx = context()
    pose = ctx.scene["plectrum"].data.root_link_pose_w
    shaft = ctx.scene["ukulele"].data.joint_pos
    pose.torch = pose.torch.float().to(device)
    shaft.torch = shaft.torch.float().to(device)
    move(ctx, 0)
    return ctx


@cache
def geometry():
    data = model(0)
    return node_frame(data.pick.node / data.driven().spans)


def move(ctx, step):
    point, basis = geometry()
    lateral = -0.002 * np.cos(step * np.pi / 6)
    local = point + basis.T @ [0, lateral, 0.00065]
    root = ORIGIN + local * [-1, -1, 1] - [0, 0.017, 0.003]
    pose = ctx.scene["plectrum"].data.root_link_pose_w.torch
    pose[0, :3] = torch.as_tensor(root, device=pose.device)
    shaft = ctx.scene["ukulele"].data.joint_pos.torch
    shaft[0, 0] = 0.02 + 0.001 * np.sin(step)


def setup_frame(device):
    ctx = scene(device)
    env = environment(ctx)
    task = strict_audio.configure(tuning(), lambda _: model(0))
    assert strict_audio.start(env, ctx, task)
    assert ctx.string_audio.rows.device.type == device
    return env, ctx


def advance(ctx, step):
    move(ctx, step)
    ctx.on_contact_substep(ctx, step / 240)


def advance_pair(env, ctx, direct, frame):
    for step in range(8 * frame + 1, 8 * frame + 9):
        advance(ctx, step)
        advance(direct, step)
        env.sim.step += 1


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_frame_equivalence(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    env, ctx = setup_frame(device)
    direct = scene(device)
    blocks = []
    live = bind_strings(direct, model(0), blocks.append, retain=True)
    recorder = ctx.string_audio.recorder
    recorder.render = Mock(wraps=recorder.render)
    for frame in range(2):
        advance_pair(env, ctx, direct, frame)
        assert recorder.position == frame * 1600
        strict_audio.publish(env, ctx)
        assert recorder.render.call_count == frame + 1
    assert ctx.calls == direct.calls
    recording = strict_audio.finish(ctx, 2)
    assert recording.payload == live.finish(3200)[0]
    pressure = np.vstack([block.pressure_pa for block in blocks])
    assert pressure.any()
    np.testing.assert_array_equal(recording.pressure.reshape(-1, 1), pressure)
    recording.verify()


def fail(*args):
    raise RuntimeError("injected")


def test_deadline_retry(monkeypatch):
    env, ctx = setup_frame("cpu")
    receiver = ctx.strict_receiver
    recorder = receiver.drive.recorder
    with pytest.raises(ValueError, match="missing A05"):
        ctx.on_contact_substep(ctx, 2 / 240)
    for step in range(1, 9):
        advance(ctx, step)
        env.sim.step += 1
    with monkeypatch.context() as patch:
        patch.setattr(recorder, "render", fail)
        with pytest.raises(RuntimeError, match="injected"):
            strict_audio.publish(env, ctx)
    assert recorder.position == receiver.received == 0
    with monkeypatch.context() as patch:
        patch.setattr(receiver, "append", fail)
        with pytest.raises(RuntimeError, match="injected"):
            strict_audio.publish(env, ctx)
    assert recorder.position == 1600
    assert receiver.received == 0
    with monkeypatch.context() as patch:
        patch.setattr(receiver, "_check_patch", fail)
        with pytest.raises(RuntimeError, match="injected"):
            strict_audio.publish(env, ctx)
    assert recorder.position == receiver.received == 1600
    assert not receiver.adc
    strict_audio.publish(env, ctx)
    strict_audio.finish(ctx, 1).verify()

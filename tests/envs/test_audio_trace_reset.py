"""Environment audio reset applies one mask to legacy and device state."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sensetwin.envs.env import ManagerTaskEnv


def test_audio_reset_touches_only_selected_lanes():
    calls = []

    def sensor(name):
        def reset_trace(mask):
            calls.append((name, "trace", mask.copy()))

        def reset_device(mask):
            calls.append((name, "device", mask.clone()))

        return SimpleNamespace(
            reset_traces=reset_trace, _device_sampler=object(),
            reset_device=reset_device,
        )

    entries = (SimpleNamespace(name="left"), SimpleNamespace(name="right"))
    sensors = SimpleNamespace(audio_entries=lambda: entries)
    env = SimpleNamespace(
        num_envs=3, device="cpu",
        cfg=SimpleNamespace(sensors=sensors),
        scene={"audio_left": sensor("left"), "audio_right": sensor("right")},
        _all_env_ids=lambda: [0, 1, 2],
    )
    env._reset_audio_device = lambda sensor, mask: (
        ManagerTaskEnv._reset_audio_device(env, sensor, mask)
    )
    ManagerTaskEnv._reset_audio_diagnostics(env, [1], None)
    assert len(calls) == 4
    for _name, kind, mask in calls:
        expected = np.array([False, True, False])
        if kind == "trace":
            np.testing.assert_array_equal(mask, expected)
        else:
            assert mask.tolist() == expected.tolist()
            assert mask.device.type == "cpu"


def test_audio_reset_accepts_warp_environment_mask():
    class WarpMask:
        def numpy(self):
            return np.array([False, True, False])

    calls = []

    def reset_trace(mask):
        calls.append(("trace", mask.copy()))

    def reset_device(mask):
        calls.append(("device", mask.clone()))

    sensor = SimpleNamespace(
        reset_traces=reset_trace, _device_sampler=object(),
        reset_device=reset_device,
    )
    sensors = SimpleNamespace(
        audio_entries=lambda: (SimpleNamespace(name="mic"),))
    env = SimpleNamespace(
        num_envs=3, device="cpu",
        cfg=SimpleNamespace(sensors=sensors),
        scene={"audio_mic": sensor}, _all_env_ids=lambda: [0, 1, 2],
        _audio_source_runtime=None,
    )
    env._reset_audio_device = lambda item, mask: (
        ManagerTaskEnv._reset_audio_device(env, item, mask)
    )

    ManagerTaskEnv._reset_audio_diagnostics(env, [1], WarpMask())

    expected = np.array([False, True, False])
    np.testing.assert_array_equal(calls[0][1], expected)
    assert calls[1][1].tolist() == expected.tolist()


@pytest.mark.parametrize(
    "make_ids",
    [
        pytest.param(lambda: [1], id="list"),
        pytest.param(lambda: np.array([1]), id="numpy"),
        pytest.param(lambda: torch.tensor([1]), id="cpu-tensor"),
        pytest.param(
            lambda: torch.tensor([1], device="cuda"),
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is unavailable",
            ),
            id="cuda-tensor",
        ),
    ],
)
def test_no_audio_reset_accepts_host_and_tensor_ids(make_ids):
    def unexpected_audio_reset(*_args):
        pytest.fail("no-audio reset touched audio device state")

    sensors = SimpleNamespace(
        no_audio=True, audio_entries=None, audio_observe=(),
    )
    env = SimpleNamespace(
        num_envs=3, device="cpu",
        cfg=SimpleNamespace(sensors=sensors),
        scene={}, _all_env_ids=lambda: [0, 1, 2],
        _audio_source_runtime=None,
        _reset_audio_device=unexpected_audio_reset,
    )

    ManagerTaskEnv._reset_audio_diagnostics(env, make_ids(), None)

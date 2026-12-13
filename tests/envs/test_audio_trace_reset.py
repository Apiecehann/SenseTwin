"""Environment audio reset applies one mask to legacy and device state."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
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

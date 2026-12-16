"""Guard the native control and solver clocks when inspecting O01 on the lab grid."""

import numpy as np
import pytest
from sensetwin.envs.sim2real_bench.multimodal.geometry import exposure_clock
from sensetwin.envs.sim2real_bench.multimodal.tool_data import tool_clock, tool_wave


@pytest.mark.parametrize("n", [118, 716, 802])
def test_each_tool_target_follows_the_observation(n):
    ts, ticks, seen, future = tool_clock(n)
    assert np.all((ticks / 2000 <= ts + 1e-12) & (ts < (ticks + 1) / 2000))
    assert np.all(((seen + 1) / 100 <= ts + 1e-12) & (future / 100 >= ts - 1e-12))
    assert np.all((seen < future) & (future < n))
    assert np.all((ts - (seen + 1) / 100) < 0.01) and np.all((future / 100 - ts) < 0.01)
    timing = np.repeat(np.c_[ticks / 2000, ticks / 2000, ts, np.ones(len(ts))][:, None, :], 2, axis=1)
    task = {"source": "O01_verified_tool_replay"}
    assert exposure_clock(task, timing)
    assert not exposure_clock({}, timing)
    timing[0, 1, 0] += 1 / 2000
    assert not exposure_clock(task, timing)


def test_tool_wave_respects_initial_history_and_partial_tail():
    x = np.zeros(716 * 480, "<i2")
    x[900] = 23000
    wave, mel = tool_wave(x)
    assert len(wave) == 213 * 1600 and len(mel) == 213
    x[1600:] = (10000 * np.sin(2 * np.pi * 1000 * np.arange(len(x) - 1600) / 48000)).astype("<i2")
    altered = tool_wave(x)[1]
    assert np.array_equal(altered[0], mel[0])
    assert not np.array_equal(altered[-1], mel[-1])
    x[214 * 1600 :] = -2000
    assert np.array_equal(altered, tool_wave(x)[1])

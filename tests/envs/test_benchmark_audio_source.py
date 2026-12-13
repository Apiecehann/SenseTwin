"""Configuration boundary for unsupported Bench device-audio integration."""
from __future__ import annotations

import pytest

from sensetwin.envs.sim2real_bench import all_tasks
from sensetwin.envs.sim2real_bench.benchmark_config import benchmark_cfg
from sensetwin.envs.sim2real_bench.benchmark_env import BenchmarkEnv
from sensetwin.sim.audio import AudioSourceCfg


def test_benchmark_rejects_audio_source_before_preflight(monkeypatch):
    cfg = benchmark_cfg(all_tasks()["tac_06_credit_card_pos"])
    cfg.sensors.audio_source = AudioSourceCfg(sensor="mic", device="cpu")

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported audio source reached preflight")

    monkeypatch.setattr(
        "sensetwin.sim.preflight.preflight_launch", forbidden
    )
    with pytest.raises(ValueError, match="BenchmarkEnv.*audio_source"):
        BenchmarkEnv(cfg)


def test_benchmark_none_keeps_existing_initialization(monkeypatch):
    cfg = benchmark_cfg(all_tasks()["tac_06_credit_card_pos"])

    def reached_preflight(*args, **kwargs):
        raise RuntimeError("preflight reached")

    monkeypatch.setattr(
        "sensetwin.sim.preflight.preflight_launch", reached_preflight
    )
    with pytest.raises(RuntimeError, match="preflight reached"):
        BenchmarkEnv(cfg)

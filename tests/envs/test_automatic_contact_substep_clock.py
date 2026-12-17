"""Pre-physics clock anchoring for optional substep-force capture."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.envs.env import ManagerTaskEnv
from sensetwin.envs.sim2real_bench.benchmark_lifecycle import _LifecycleMixin


def test_substep_capture_defaults_off_and_capacity_is_validated():
    cfg = AutomaticContactCfg()
    assert cfg.capture_substeps is False
    assert cfg.substep_force_capacity == 262144
    with pytest.raises(ValueError, match="capture_substeps"):
        AutomaticContactCfg(capture_substeps=1)
    with pytest.raises(ValueError, match="capacity"):
        AutomaticContactCfg(substep_force_capacity=0)


def test_manager_clock_is_anchored_before_physics_with_sample_index():
    calls = []
    recorder = SimpleNamespace(
        capture_substeps=True,
        seek_acoustic_clock=lambda *args: calls.append(args))
    env = SimpleNamespace(
        _automatic_contact_runtime=SimpleNamespace(sample_index=4),
        _automatic_contact_recorder=recorder,
        sim=SimpleNamespace(get_physics_step_count=lambda: 123),
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.005)))
    ManagerTaskEnv.prepare_automatic_contacts(env)
    assert calls == [(123 * 0.005, 4)]


def test_bench_clock_uses_physics_step_count_not_control_horizon():
    calls = []
    recorder = SimpleNamespace(
        capture_substeps=True,
        seek_acoustic_clock=lambda *args: calls.append(args))
    env = SimpleNamespace(
        _automatic_contact_runtime=SimpleNamespace(sample_index=7),
        _automatic_contact_recorder=recorder,
        sim=SimpleNamespace(get_physics_step_count=lambda: 200),
        cfg=SimpleNamespace(sim=SimpleNamespace(dt=0.005)))
    _LifecycleMixin.prepare_automatic_contacts(env)
    assert calls == [(1.0, 7)]

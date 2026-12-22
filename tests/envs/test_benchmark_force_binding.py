"""CPU coverage for Bench normal-force selection and invalidation."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sensetwin.envs.sim2real_bench.benchmark_config import BenchmarkEnvCfg
from sensetwin.envs.sim2real_bench.benchmark_force_binding import ForceBinding
from sensetwin.sim.backends.newton_pair_force import PairNormalForce

FLAG = "SENSETWIN_BENCH_BATCH_NORMAL_FORCES"


def test_config_reads_current_environment(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert BenchmarkEnvCfg().benchmark_batch_normal_forces is True
    monkeypatch.setenv(FLAG, "0")
    cfg = BenchmarkEnvCfg()
    monkeypatch.setenv(FLAG, "1")
    assert BenchmarkEnvCfg().benchmark_batch_normal_forces is True
    assert cfg.benchmark_batch_normal_forces is False


@pytest.mark.parametrize("value", ["", "true", " 1", "2", "off"])
def test_invalid_flag_and_explicit_override(monkeypatch, value):
    monkeypatch.setenv(FLAG, value)
    with pytest.raises(ValueError, match=FLAG):
        BenchmarkEnvCfg()
    cfg = BenchmarkEnvCfg(benchmark_batch_normal_forces=False)
    assert cfg.benchmark_batch_normal_forces is False


@pytest.fixture
def backend(monkeypatch):
    api = SimpleNamespace(
        can_batch=Mock(return_value=True),
        PairNormalForceBatch=Mock(side_effect=lambda monitors: object()),
    )
    monkeypatch.setitem(
        sys.modules, "sensetwin.sim.backends.newton_pair_batch", api
    )
    return api


@pytest.fixture
def manager():
    model = SimpleNamespace(shape_label=["/env_0/a", "/env_0/b"])
    return SimpleNamespace(get_model=lambda: model)


@pytest.fixture
def monitors(manager):
    return tuple(
        PairNormalForce(manager, ["a"], ["b"], 1, "cpu") for _ in range(3)
    )


def test_no_construction_when_disabled_or_empty(backend, monitors):
    binding = ForceBinding()
    assert binding.select(False, {"a": monitors[0]}, {}) is None
    assert binding.reason == "disabled"
    assert binding.select(True, {}, {}) is None
    assert binding.reason == "empty"
    backend.can_batch.assert_not_called()
    backend.PairNormalForceBatch.assert_not_called()


def test_binding_order_and_replacement(backend, monitors):
    binding = ForceBinding()
    a, b, c = monitors
    pairs = {"a": a, "b": b}
    pads = {"pad": c}
    first = binding.select(True, pairs, pads)
    assert binding.path == "batch"
    assert binding.reason is None
    assert binding.select(True, pairs.copy(), pads) is first
    backend.can_batch.assert_called_once_with(monitors)
    backend.PairNormalForceBatch.assert_called_once_with(monitors)
    pairs = {"b": b, "a": a}
    second = binding.select(True, pairs, pads)
    assert second is not first
    backend.PairNormalForceBatch.assert_called_with((b, a, c))
    pads["pad"] = a
    assert binding.select(True, pairs, pads) is not second
    backend.PairNormalForceBatch.assert_called_with((b, a, a))


def test_source_layout_and_group_changes(backend, monitors):
    binding = ForceBinding()
    monitor = monitors[0]
    pairs = {"a": monitor}
    first = binding.select(True, pairs, {})
    monitor.manager = object()
    second = binding.select(True, pairs, {})
    assert second is not first
    monitor.num_envs = 2
    third = binding.select(True, pairs, {})
    assert third is not second
    assert binding.select(True, {}, pairs) is not third
    assert backend.can_batch.call_count == 4


def test_custom_monitor_falls_back_as_a_group(backend, monitors):
    binding = ForceBinding()
    pairs = {"a": monitors[0]}
    pads = {"pad": monitors[1]}
    first = binding.select(True, pairs, pads)
    backend.can_batch.return_value = False
    pads["pad"].read = Mock()
    assert binding.select(True, pairs, pads) is None
    assert binding.path == "individual"
    assert binding.reason == "incompatible"
    pads["pad"] = object()
    assert binding.select(True, pairs, pads) is None
    backend.PairNormalForceBatch.assert_called_once()
    backend.can_batch.return_value = True
    pads["pad"] = monitors[2]
    assert binding.select(True, pairs, pads) is not first


@pytest.mark.parametrize("field", ["first", "second", "world"])
def test_selector_mutation_disables_group(backend, monitors, field):
    binding = ForceBinding()
    pairs = {"a": monitors[0]}
    pads = {"pad": monitors[1]}
    first = binding.select(True, pairs, pads)
    selector = getattr(monitors[1], field)
    original = selector.clone()
    selector.fill_(-1)
    assert binding.select(True, pairs, pads) is None
    assert binding.path == "individual"
    assert ForceBinding().select(True, pairs, pads) is None
    backend.PairNormalForceBatch.assert_called_once()
    setattr(monitors[1], field, original)
    assert binding.select(True, pairs, pads) is not first
    assert binding.path == "batch"


@torch.inference_mode()
def test_static_inference_selectors_allow_reuse(backend, manager):
    monitor = PairNormalForce(manager, ["a"], ["b"], 1, "cpu")
    binding = ForceBinding()
    pairs = {"a": monitor}
    first = binding.select(True, pairs, {})
    assert binding.select(True, pairs, {}) is first
    monitor.first = monitor.first.clone()
    assert binding.select(True, pairs, {}) is not first
    assert binding.path == "batch"


def test_failed_construction_retries(backend, monitors):
    binding = ForceBinding()
    pairs = {"a": monitors[0]}
    backend.PairNormalForceBatch.side_effect = RuntimeError("failed")
    with pytest.raises(RuntimeError, match="failed"):
        binding.select(True, pairs, {})
    backend.PairNormalForceBatch.side_effect = None
    assert binding.select(True, pairs, {}) is not None

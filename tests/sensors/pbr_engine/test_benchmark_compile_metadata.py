"""Benchmark environment isolation and optional compile-report metadata."""
import os
from types import SimpleNamespace

import pytest

from scripts import benchmark_sonic_collide as benchmark


@pytest.mark.parametrize("preset", [None, "8"])
def test_single_thread_environment_only_fills_unset_variables(monkeypatch,
                                                             preset):
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    if preset is not None:
        monkeypatch.setenv(names[0], preset)
    benchmark._single_thread_environment()
    assert os.environ[names[0]] == (preset or "1")
    assert os.environ[names[1]] == os.environ[names[2]] == "1"


def test_environment_is_set_before_spawn(monkeypatch):
    calls = []
    original_environment = benchmark._single_thread_environment

    def environment():
        original_environment()
        calls.append("environment")

    def start():
        calls.append("start")
        assert all(os.environ[name] == "1" for name in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"))

    context = SimpleNamespace(
        Queue=lambda: SimpleNamespace(get=lambda **kwargs: {"ok": True}),
        Process=lambda **kwargs: SimpleNamespace(
            start=start, is_alive=lambda: False, join=lambda _seconds: None))
    sampler = SimpleNamespace(start=lambda: None, stop_sampling=lambda: [])
    monkeypatch.setattr(benchmark, "_single_thread_environment", environment)
    monkeypatch.setattr(benchmark.mp, "get_context", lambda _name: context)
    monkeypatch.setattr(benchmark, "_Sampler", lambda *_args: sampler)
    args = SimpleNamespace(skip_friction_compile=False, render=False,
                           wav_out="unused.wav", sample_interval=.1)
    benchmark._execute_worker(args, "unused")
    assert calls == ["environment", "start"]
    assert os.environ["PBR_NATIVE_LIB"].endswith("pbr_principled.dll")


def test_compile_report_is_optional_and_preserves_payload():
    metadata = {"compile": {"workers": 4, "compile_s": .25}}
    assert benchmark._compile_report(metadata) == {"compile": metadata[
        "compile"]}
    assert benchmark._compile_report({}) == {}


def test_compile_plan_always_closes_and_reports_metadata(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import prepared
    closed = []
    metadata = {"compile": {"workers": 2}}
    plan = SimpleNamespace(reference_metadata=lambda: metadata,
                           close=lambda: closed.append(True))
    monkeypatch.setattr(prepared, "prepare_source_plan",
                        lambda *_args: plan)
    stages = {}
    assert benchmark._compile_plan(object(), object(), stages) == {
        "compile": metadata["compile"]}
    assert closed == [True]
    assert "friction_source_compile_s" in stages

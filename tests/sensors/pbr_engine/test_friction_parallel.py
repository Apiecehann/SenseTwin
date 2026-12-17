"""Native friction batching, caller-thread state and semantic barriers."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import pytest

import test_friction_render as render_tests
from test_friction_render import (
    N, _bank, _listener, _observation, _prepare, _renderer, _source,
    native_lib,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_cache import (
    ComponentRadiationCache,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_moving_geometry_warp import (
    native_batch_scope,
)
from sensetwin.sensors.audio.pbr_engine.render import friction, friction_batch
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    FrictionRenderError, PreparedFrictionRender,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.native_batch import PbrJobKind


def _aperture_radiation(count=1):
    aperture = SurfaceAperture(
        np.zeros((1, 3)), np.ones(1), [(1000.0, 1.0)],
        lambda index, points: np.full(len(points), index + 1.0),
    )
    return AssemblyRadiationSource(
        (aperture,) * count, {}, (np.ones((1, 1)),) * count,
        np.array([1000.0]), (np.zeros(1),) * count, (None,) * count, 1,
    )


def _moving_listener():
    positions = np.column_stack((
        2.0 + 0.01 * np.arange(N) / N,
        np.zeros(N), np.zeros(N)))
    return replace(_listener(), positions=positions, moving=True)


def test_audio_render_paths_have_no_python_pool():
    from sensetwin.sensors.audio.pbr_engine import render

    root = Path(render.__file__).parent
    energy = {"modal_energy_objects.py", "modal_energy.py",
              "modal_energy_native.py", "modal_energy_impacts.py",
              "channel_dispatch.py"}
    for path in root.rglob("*.py"):
        if path.name not in energy:
            source = path.read_text(encoding="utf-8")
            assert "ThreadPoolExecutor" not in source, path
    assert not (root / "friction_parallel.py").exists()


def test_legacy_workers_argument_matches_serial_moving_banks(native_lib,
                                                             monkeypatch):
    monkeypatch.setattr(
        render_tests, "_radiation", _aperture_radiation)
    renderer = _renderer(native_lib)
    observations = _observation((_source("a", local=True),
                                 _source("b", local=True)))
    serial = _prepare(renderer, observations)
    batched = _prepare(renderer, observations)
    token = active_listener.set(_moving_listener())
    try:
        with native_batch_scope(renderer.native_batch):
            expected, _ = render_prepared_raw(
                renderer, serial, False, workers=1)
            actual, _ = render_prepared_raw(renderer, batched, False)
    finally:
        active_listener.reset(token)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=1.0e-14)
    assert np.max(np.abs(actual)) > 0.0


def test_gain_cache_is_caller_owned_and_shared(native_lib, monkeypatch):
    monkeypatch.setattr(render_tests, "_radiation", _aperture_radiation)
    renderer = _renderer(native_lib)
    observations = _observation((_source("a"), _source("b")))
    first = _prepare(renderer, observations)
    second = _prepare(renderer, observations)
    seen = []
    original = ComponentRadiationCache.project

    def counted(cache, *args, **kwargs):
        seen.append(id(cache))
        return original(cache, *args, **kwargs)

    monkeypatch.setattr(ComponentRadiationCache, "project", counted)
    token = active_listener.set(_listener())
    try:
        expected, _ = render_prepared_raw(renderer, first, False, workers=1)
        before = dict(second.cache.stats)
        actual, _ = render_prepared_raw(renderer, second, False, workers=2)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)
    assert first.cache.stats["entries"] > 0
    assert second.cache.stats["entries"] > before["entries"]
    assert seen and set(seen) == {id(first.cache), id(second.cache)}


def _fake_prepared(count):
    banks = tuple(SimpleNamespace(
        bank=replace(_bank(), frequency_hz=np.array([1000.0 + index])),
        drive=np.zeros((1, 1)), start=0) for index in range(count))
    item = SimpleNamespace(banks=banks)
    return PreparedFrictionRender((item,), 1, {})


class _BatchSpy:
    def __init__(self):
        self.calls = []

    def run(self, jobs):
        self.calls.append(tuple(jobs))
        for job in jobs:
            data = job.data.forced_audio
            np.ctypeslib.as_array(
                data.out_audio, shape=(data.n_samples,))[:] = 1.0
        return [0] * len(jobs)


def test_friction_keeps_forced_zoh_discretization_and_order(
        monkeypatch):
    prepared = _fake_prepared(4)
    spy = _BatchSpy()
    renderer = SimpleNamespace(native_batch=spy)
    listener = object()
    marker = ContextVar("friction_batch_test_marker", default=None)
    main_thread = get_ident()
    gains = []
    monkeypatch.setattr(
        friction, "_bank_window", lambda *_args: (0, 1, 0))

    def local_gains(*_args):
        gains.append((get_ident(), active_listener.get(), marker.get()))
        return np.ones(1), np.zeros(1), 0

    monkeypatch.setattr(friction_batch, "local_gains", local_gains)
    listener_token = active_listener.set(listener)
    marker_token = marker.set("caller")
    try:
        audio, _ = render_prepared_raw(renderer, prepared, False)
    finally:
        marker.reset(marker_token)
        active_listener.reset(listener_token)
    assert len(spy.calls) == 1
    jobs = spy.calls[0]
    assert {job.kind for job in jobs} == {PbrJobKind.FORCED_AUDIO}
    frequencies = [np.ctypeslib.as_array(
        job.data.forced_audio.modes, shape=(1, 4))[0, 0]
        for job in jobs]
    assert frequencies == [1000.0, 1001.0, 1002.0, 1003.0]
    assert gains == [(main_thread, listener, "caller")] * 4
    np.testing.assert_array_equal(audio, np.full(1, 4.0))


def test_continuous_batch_precedes_impact_barrier(monkeypatch):
    prepared = _fake_prepared(1)
    spy = _BatchSpy()
    seen = []

    class Impact:
        def render_raw_into(self, _renderer, audio):
            seen.append(float(audio[0]))
            audio[0] += 3.0

    prepared = replace(prepared, impacts=(Impact(),),
                       cache=SimpleNamespace(stats={"entries": 0}))
    renderer = SimpleNamespace(native_batch=spy)
    monkeypatch.setattr(
        friction, "_bank_window", lambda *_args: (0, 1, 0))
    monkeypatch.setattr(friction_batch, "local_gains",
                        lambda *_args: (np.ones(1), np.zeros(1), 0))
    audio, meta = prepared.render_raw(renderer, False)
    assert seen == [1.0]
    np.testing.assert_array_equal(audio, [4.0])
    assert meta["radiation_cache"] == {"entries": 0}


def test_native_status_is_mapped_to_friction_error(monkeypatch):
    class FailedBatch:
        def run(self, _jobs):
            raise RuntimeError("Native PBR job 0 failed with code -2")

    monkeypatch.setattr(friction, "_bank_window", lambda *_args: (0, 1, 0))
    renderer = SimpleNamespace(native_batch=FailedBatch())
    with pytest.raises(FrictionRenderError, match="failed with code -2"):
        render_prepared_raw(renderer, _fake_prepared(1), False)


def _job_frequencies(calls):
    return [[np.ctypeslib.as_array(job.data.forced_audio.modes,
                                  shape=(1, 4))[0, 0]
             for job in call] for call in calls]


def test_native_chunks_preserve_window_boundaries_and_addition_order(
        monkeypatch):
    monkeypatch.setattr(friction_batch, "_NATIVE_BANKS_PER_BATCH", 2)
    prepared = replace(_fake_prepared(5), n_samples=7)
    spans = ((0, 2, 0), (2, 4, 0), (1, 3, 0), (4, 5, 0), (5, 6, 0))
    indices = {id(bank.drive): index
               for index, bank in enumerate(prepared.sources[0].banks)}

    def local_window(_bank, drive, *_args):
        return spans[indices[id(drive)]]

    monkeypatch.setattr(friction, "_bank_window", local_window)
    spy = _BatchSpy()
    audio = np.full(7, 10.0)
    friction_batch.render_prepared(SimpleNamespace(native_batch=spy),
                                   prepared, audio)
    assert _job_frequencies(spy.calls) == [
        [1000.0, 1001.0], [1002.0, 1003.0], [1004.0]]
    np.testing.assert_array_equal(audio, [11., 12., 12., 11., 11., 11., 10.])


@pytest.mark.parametrize("count, active, expected, output", [
    (0, (), [], 7.0), (3, (False, True, False), [[1001.0]], 8.0),
    (3, (False, False, False), [], 7.0),
], ids=["empty-plans", "empty-window-chunk", "all-empty-windows"])
def test_native_empty_chunks_skip_only_inactive_banks(
        monkeypatch, count, active, expected, output):
    monkeypatch.setattr(friction_batch, "_NATIVE_BANKS_PER_BATCH", 1)
    remaining = list(active)
    monkeypatch.setattr(friction, "_bank_window", lambda *_args:
                        (0, 1, 0) if remaining.pop(0) else None)
    spy = _BatchSpy()
    audio = np.array([7.0])
    friction_batch.render_prepared(SimpleNamespace(native_batch=spy),
                                   _fake_prepared(count), audio)
    assert _job_frequencies(spy.calls) == expected
    np.testing.assert_array_equal(audio, [output])


def _fail_second_call(calls, function, *args):
    calls.append(None)
    if len(calls) == 2:
        raise RuntimeError("second chunk failed")
    return function(*args)


@pytest.mark.parametrize("stage", ["prepare", "dispatch"])
def test_native_later_chunk_failure_leaves_caller_audio_unchanged(
        monkeypatch, stage):
    monkeypatch.setattr(friction_batch, "_NATIVE_BANKS_PER_BATCH", 1)
    monkeypatch.setattr(friction, "_bank_window", lambda *_args: (0, 1, 0))
    match = "second chunk failed"
    calls, gain_calls = [], []

    def fail(*args):
        gain = lambda *_args: (np.ones(1), np.zeros(1), 0)
        return _fail_second_call(gain_calls, gain, *args)

    if stage == "prepare":
        monkeypatch.setattr(friction_batch, "local_gains", fail)
    spy = _BatchSpy()
    original = spy.run
    monkeypatch.setattr(spy, "run", lambda jobs:
                        _fail_second_call(calls, original, jobs))
    audio = np.array([7.0])
    with pytest.raises((RuntimeError, FrictionRenderError), match=match):
        friction_batch.render_prepared(SimpleNamespace(native_batch=spy),
                                       _fake_prepared(3), audio)
    np.testing.assert_array_equal(audio, [7.0])
    observed = gain_calls if stage == "prepare" else calls
    assert (len(spy.calls), len(observed)) == (1, 2)


def test_native_chunks_match_whole_batch_reference(native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    plans = tuple((replace(_bank(), frequency_hz=np.array([1000. + index])),
                   np.full((1, N), index + 1.), 0) for index in range(5))
    monkeypatch.setattr(friction, "_bank_window", lambda *_args: (0, N, 0))
    monkeypatch.setattr(friction_batch, "_NATIVE_BANKS_PER_BATCH", 64)
    expected = np.zeros(N)
    friction_batch._render_native(renderer, plans, expected, N)
    monkeypatch.setattr(friction_batch, "_NATIVE_BANKS_PER_BATCH", 2)
    actual = np.zeros(N)
    friction_batch._render_native(renderer, plans, actual, N)
    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (N,) and np.max(np.abs(actual)) > 0.0

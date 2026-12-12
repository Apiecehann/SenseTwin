"""Bounded deterministic parallelism for independent friction gain tracks."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from threading import Barrier, Lock, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

import test_friction_render as render_tests
from test_friction_render import (
    N, _listener, _observation, _prepare, _renderer, _source, native_lib,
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
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_parallel import (
    render_gain_jobs,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener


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


def test_parallel_matches_serial_for_multiple_moving_banks(native_lib):
    renderer = _renderer(native_lib)
    observations = _observation((_source("a", local=True),
                                 _source("b", local=True)))
    serial = _prepare(renderer, observations)
    parallel = _prepare(renderer, observations)
    token = active_listener.set(_moving_listener())
    try:
        expected, _ = render_prepared_raw(renderer, serial, False, workers=1)
        actual, _ = render_prepared_raw(renderer, parallel, False)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)
    assert np.max(np.abs(actual)) > 0.0


def test_parallel_worker_caches_are_isolated_and_bitwise(native_lib,
                                                         monkeypatch):
    monkeypatch.setattr(render_tests, "_radiation", _aperture_radiation)
    renderer = _renderer(native_lib)
    observations = _observation((_source("a"), _source("b")))
    serial = _prepare(renderer, observations)
    parallel = _prepare(renderer, observations)
    seen = []
    original = ComponentRadiationCache.project

    def counted(cache, *args, **kwargs):
        seen.append(id(cache))
        return original(cache, *args, **kwargs)

    monkeypatch.setattr(ComponentRadiationCache, "project", counted)
    token = active_listener.set(_listener())
    try:
        expected, _ = render_prepared_raw(renderer, serial, False, workers=1)
        before = dict(parallel.cache.stats)
        actual, _ = render_prepared_raw(renderer, parallel, False, workers=2)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, expected)
    assert serial.cache.stats["entries"] > 0
    assert parallel.cache.stats == before
    assert seen and id(parallel.cache) not in seen


def _fake_prepared(count):
    banks = tuple(SimpleNamespace(
        bank=SimpleNamespace(index=index, radiation_source=None),
        drive=np.zeros((1, 1)), start=0) for index in range(count))
    item = SimpleNamespace(banks=banks)
    return SimpleNamespace(sources=(item,), n_samples=1)


def _fake_window(_bank, _drive, _start, _n_samples):
    return 0, 1, 0


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_is_bounded_ordered_and_copies_context(workers):
    count = workers * 2
    prepared = _fake_prepared(count)
    audio = np.zeros(1)
    listener = object()
    marker = ContextVar("friction_parallel_test_marker", default=None)
    barrier = Barrier(workers)
    lock = Lock()
    active = 0
    maximum = 0
    contexts = []
    worker_threads = set()
    rendered = []
    main_thread = get_ident()
    token = active_listener.set(listener)
    marker_token = marker.set("copied")
    try:
        def gains(bank, _start, _stop, _offset, _margin):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
                contexts.append((active_listener.get(), marker.get()))
                worker_threads.add(get_ident())
            if bank.index < workers:
                barrier.wait(timeout=2.0)
            with lock:
                active -= 1
            return None

        def render(_renderer, bank, _drive, _audio, _drive_start, _start,
                   _stop, _margin, _gains):
            rendered.append((bank.index, get_ident()))
            _audio[0] += 1.0

        render_gain_jobs(
            object(), prepared, audio, workers, _fake_window, gains, render)
    finally:
        marker.reset(marker_token)
        active_listener.reset(token)
    assert maximum == workers
    assert [index for index, _thread in rendered] == list(range(count))
    assert all(thread == main_thread for _index, thread in rendered)
    assert contexts == [(listener, "copied")] * count
    assert main_thread not in worker_threads
    assert audio[0] == count


def test_worker_exception_propagates():
    prepared = _fake_prepared(4)

    def gains(bank, _start, _stop, _offset, _margin):
        if bank.index == 1:
            raise LookupError("worker gain failed")
        return None

    def render(_renderer, bank, *_args):
        if bank.index != 0:
            raise AssertionError("failed gain must not reach native output")

    with pytest.raises(LookupError, match="worker gain failed"):
        render_gain_jobs(
            object(), prepared, np.zeros(1), 2, _fake_window, gains, render)


@pytest.mark.parametrize("workers", [0, 5, True, 1.5])
def test_worker_count_is_bounded_and_validated(workers):
    with pytest.raises(ValueError, match="1 through 4"):
        render_gain_jobs(
            object(), _fake_prepared(0), np.zeros(1), workers,
            _fake_window, lambda *_args: None, lambda *_args: None)

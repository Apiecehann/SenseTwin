"""Ordered friction preparation and worker-boundary regressions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
from time import sleep

import numpy as np
import pytest

from test_friction_render import (
    _cross_plan, _listener, _observation, _renderer, _source, native_lib,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_cache import (
    ComponentRadiationCache,
)
from sensetwin.sensors.audio.pbr_engine.physics import radiation_cache
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObject
from sensetwin.sensors.audio.pbr_engine.render import friction_plan
from sensetwin.sensors.audio.pbr_engine.preparation import pool
from sensetwin.sensors.audio.pbr_engine.render import friction_bank
from sensetwin.sensors.audio.pbr_engine.render.friction_prepared import (
    prepare_friction_source,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from test_friction_render import SPEC


def _sources(count=4):
    return tuple(_source(f"s{index}", force=1.0 + index,
                         power=10.0 + index, position=(index, 0., 0.))
                 for index in range(count))


def _prepared(native_lib, workers, count=4):
    return prepare_friction_source(
        _renderer(native_lib), _observation(_sources(count)),
        plans=((0., 0.1, _cross_plan()),), workers=workers)


def _assert_same(left, right):
    assert [item.source.source_id for item in left.sources] == [
        item.source.source_id for item in right.sources]
    for first, second in zip(left.sources, right.sources):
        np.testing.assert_allclose(first.position, second.position,
                                   rtol=1.e-13, atol=1.e-14)
        np.testing.assert_allclose(first.power_w, second.power_w,
                                   rtol=1.e-13, atol=1.e-14)
        assert [bank.group for bank in first.banks] == [
            bank.group for bank in second.banks]
        for a, b in zip(first.banks, second.banks):
            np.testing.assert_allclose(a.drive, b.drive,
                                       rtol=1.e-13, atol=1.e-14)
    _assert_energy(left, right)


def _assert_energy(left, right):
    assert set(left.meta["modal_energy"]) == set(right.meta["modal_energy"])
    for key in left.meta["modal_energy"]:
        for field in ("input_work_j", "radiated_energy_j",
                      "nonradiative_loss_j"):
            assert left.meta["modal_energy"][key][field] == pytest.approx(
                right.meta["modal_energy"][key][field], rel=1.e-12, abs=1.e-14)


def test_worker_one_and_four_keep_order_plans_and_energy(native_lib):
    serial = _prepared(native_lib, 1)
    parallel = _prepared(native_lib, 4)
    _assert_same(serial, parallel)
    assert parallel.meta["compile"]["workers"] == 4
    assert parallel.meta["compile"]["active_sources"] == 4
    assert parallel.meta["compile"]["silent_sources"] == 0
    assert parallel.meta["compile"]["prepare_s"] >= 0.0
    assert parallel.meta["compile"]["compile_s"] >= 0.0


def test_out_of_order_completion_is_stored_by_original_index():
    finished = []

    def operation(item):
        index, delay = item
        sleep(delay)
        finished.append(index)
        return index * 10

    results, meta = pool.compile_sources(
        ((0, .08), (1, .04), (2, 0.)), operation, workers=3)
    assert results == (0, 10, 20)
    assert finished == [2, 1, 0]
    assert meta["workers"] == 3


def test_worker_one_executes_in_caller_thread():
    caller = threading.get_ident()
    threads = []

    def operation(item):
        threads.append(threading.get_ident())
        return item

    results, meta = pool.compile_sources((1, 2), operation, workers=1)
    assert results == (1, 2)
    assert threads == [caller, caller]
    assert meta["workers"] == 1


def test_failure_cancels_pending_drains_and_returns_no_results(monkeypatch):
    release = threading.Event()
    real_completed = pool.as_completed
    submitted = []
    calls = []

    class RecordingExecutor(ThreadPoolExecutor):
        def submit(self, operation, item):
            future = super().submit(operation, item)
            submitted.append(future)
            return future

    def completed(futures):
        release.set()
        return real_completed(futures)

    def operation(index):
        calls.append(index)
        if index == 0:
            raise ValueError("observed compile failure")
        return index

    monkeypatch.setattr(pool, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(pool, "as_completed", completed)
    with pytest.raises(ValueError, match="observed compile failure"):
        pool._run_ordered((0, 1, 2), operation, 1, [None] * 3)
    assert len(submitted) == 3
    assert all(future.done() for future in submitted)
    assert all(future.cancelled() for future in submitted[1:])
    assert calls == [0]


def test_compile_workers_do_not_touch_native_listener_or_projection(native_lib,
                                                                  monkeypatch):
    caller = threading.get_ident()
    threads = []
    native_threads = []
    projection_threads = []
    original_plan = friction_bank.source_plan
    original_project = ComponentRadiationCache.project
    original_aperture = radiation_cache.project_aperture
    token = active_listener.set(_listener())

    def counted_plan(*args, **kwargs):
        threads.append(threading.get_ident())
        if threading.get_ident() != caller:
            assert active_listener.get() is None
        return original_plan(*args, **kwargs)

    def counted_project(*args, **kwargs):
        projection_threads.append(threading.get_ident())
        return original_project(*args, **kwargs)

    def counted_aperture(*args, **kwargs):
        projection_threads.append(threading.get_ident())
        return np.zeros((1, 1), dtype=complex)

    def native_run(_jobs):
        native_threads.append(threading.get_ident())
        return run(_jobs)

    try:
        monkeypatch.setattr(friction_bank, "source_plan", counted_plan)
        monkeypatch.setattr(ComponentRadiationCache, "project",
                            counted_project)
        monkeypatch.setattr(radiation_cache, "project_aperture",
                            counted_aperture)
        renderer = _renderer(native_lib)
        run = renderer.native_batch.run
        monkeypatch.setattr(renderer.native_batch, "run", native_run)
        prepared = prepare_friction_source(
            renderer, _observation(_sources(2)),
            plans=((0., 0.1, _cross_plan()),), workers=2)
        for item in prepared.sources:
            for bank in item.banks:
                assert bank.bank.radiation_source.cache is prepared.cache
        prepared.cache.project(object(), [1000.], [0., 0., 0.])
        prepared.render_raw(renderer, False)
    finally:
        active_listener.reset(token)
    assert len(threads) == 2 and caller not in threads
    assert projection_threads and set(projection_threads) == {caller}
    assert native_threads and set(native_threads) == {caller}


def test_silent_sources_do_not_submit_compile_work(native_lib, monkeypatch):
    silent = replace(_source("silent"), tangential_force_world_n=np.zeros(
        (2, 3)), power_w=np.zeros(2))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("unexpected compile operation")

    monkeypatch.setattr(friction_bank, "source_plan", forbidden)
    prepared = prepare_friction_source(
        _renderer(native_lib), _observation((silent,)), workers=4)
    assert prepared.sources == ()
    assert prepared.meta["compile"]["workers"] == 0
    assert prepared.meta["compile"]["active_sources"] == 0
    assert prepared.meta["compile"]["silent_sources"] == 1


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_worker_counts_are_rejected(native_lib, workers):
    with pytest.raises(ValueError, match="positive integer"):
        _prepared(native_lib, workers, count=1)


def test_default_is_serial_and_worker_override_is_honored(monkeypatch):
    assert pool.default_workers() == 1
    monkeypatch.setattr(pool, "default_workers", lambda: 3)
    _results, meta = pool.compile_sources((1,), lambda item: item)
    assert meta["workers"] == 3


def test_prepare_failure_never_enters_energy_or_returns_partial_plans(
        native_lib, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import friction_prepared

    def failed(*_args, **_kwargs):
        raise ValueError("source compile failed")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("failed compile must not reach energy audit")

    monkeypatch.setattr(friction_bank, "source_plan", failed)
    monkeypatch.setattr(friction_prepared, "_prepare_energy", forbidden)
    with pytest.raises(ValueError, match="source compile failed"):
        _prepared(native_lib, 2, count=1)


def test_standalone_compile_workers_share_component_cache(native_lib,
                                                        monkeypatch):
    caller = threading.get_ident()
    compile_threads = []
    caches = []
    original = friction_plan.compile_group_plan

    def counted(*args, **kwargs):
        compile_threads.append(threading.get_ident())
        caches.append(kwargs["component_cache"])
        return original(*args, **kwargs)

    sources = (_source("a", local=True), _source("b", local=True))
    objects = (GroupObject("A", SPEC, 1.), GroupObject("B", SPEC, 1.))
    obs = replace(_observation(sources), group_objects=objects,
                  group_auto_measured=True)
    monkeypatch.setattr(friction_plan, "compile_group_plan", counted)
    prepared = prepare_friction_source(_renderer(native_lib), obs, workers=2)
    assert len(compile_threads) == 2 and caller not in compile_threads
    assert caches[0] is caches[1]
    counters = prepared.meta["compile"]
    assert counters["component_cache_misses"] == 2
    assert counters["component_cache_hits"] == 2

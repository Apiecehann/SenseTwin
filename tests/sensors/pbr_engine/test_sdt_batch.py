"""Pure-SDT generic batch dispatch and mandatory native binding."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind,
)


class _BatchSpy:
    def __init__(self):
        self.calls = []

    def run(self, jobs):
        self.calls.append(tuple(jobs))
        for job in jobs:
            name = "fluid" if job.kind == PbrJobKind.SDT_FLUID else "lugre"
            data = getattr(job.data, name)
            np.ctypeslib.as_array(
                data.out_audio, shape=(data.n_samples,))[:] = 0.25
        return [0] * len(jobs)


def _fluid(renderer, drops=()):
    n = 8
    return renderer._call_fluid_c(
        np.ones(n), np.zeros(n), np.ones(n), np.ones(n), np.zeros(n),
        0.001, 0.004, 1.8, 0.14, 1.05, 1.0, 1.0, 0.12, 0.04, 3.2, 0.0,
        drops, 17, n_samples=n)


def _lugre(renderer):
    return renderer._call_lugre_c(
        [500.0], [0.05], [0.1], [1.0], "steel",
        np.full(8, 0.1), np.ones(8), 17, 0.2)


def test_fluid_uses_one_pure_sdt_job_with_sorted_drops():
    renderer = make_renderer()
    spy = _BatchSpy()
    renderer.native_batch = spy
    audio = _fluid(renderer, [(0.00005, 0.003, 0.2),
                              (0.0001, 0.002, 0.1)])
    assert len(spy.calls) == 1
    job, = spy.calls[0]
    assert job.kind == PbrJobKind.SDT_FLUID
    data = job.data.fluid
    assert data.n_drops == 2 and data.n_samples == 8
    assert job.sample_rate == 48000.0
    times = np.ctypeslib.as_array(data.drop_times_s, shape=(2,))
    radii = np.ctypeslib.as_array(data.drop_radii_m, shape=(2,))
    amps = np.ctypeslib.as_array(data.drop_amps, shape=(2,))
    np.testing.assert_allclose(times, [0.00005, 0.0001])
    np.testing.assert_allclose(radii, [0.003, 0.002])
    np.testing.assert_allclose(amps, [0.2, 0.1])
    np.testing.assert_array_equal(audio, np.full(8, 0.25))


def test_lugre_uses_one_pure_sdt_job():
    renderer = make_renderer()
    spy = _BatchSpy()
    renderer.native_batch = spy
    audio = _lugre(renderer)
    assert len(spy.calls) == 1
    job, = spy.calls[0]
    assert job.kind == PbrJobKind.SDT_LUGRE
    data = job.data.lugre
    assert (data.n_modes, data.n_samples) == (1, 8)
    assert data.k_static > data.k_dynamic > 0.0
    np.testing.assert_array_equal(audio, np.full(8, 0.25))


def test_sdt_status_maps_to_runtime_error():
    class Export:
        def __call__(self, jobs, count, options, statuses):
            statuses[0] = -2
            return 0

    renderer = make_renderer()
    renderer.native_batch = NativeBatch(SimpleNamespace(
        sdt_pbr_run_jobs=Export()))
    with pytest.raises(RuntimeError, match="Native SDT SDT_FLUID failed"):
        _fluid(renderer)


def test_missing_batch_has_no_sdt_fallback():
    renderer = make_renderer()
    renderer.native_batch = None
    with pytest.raises(AttributeError, match="NoneType.*run"):
        _fluid(renderer)
    with pytest.raises(AttributeError, match="NoneType.*run"):
        _lugre(renderer)

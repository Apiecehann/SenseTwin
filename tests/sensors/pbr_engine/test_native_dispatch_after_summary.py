"""Native channel dispatch stays live after serial summary audits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import inspect
from types import SimpleNamespace
from threading import Barrier

import numpy as np

from test_native_batch import _pulse_inputs
from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.render import (
    renderer as renderer_module,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import (
    NativeBatch, PbrJobKind, make_job,
)


def test_spatial_dispatch_has_no_outer_native_lock():
    source = inspect.getsource(renderer_module.PBRPhysicalRenderer)
    assert "locked_batch" not in source
    guard = Path(renderer_module.__file__).with_name("native_batch_guard.py")
    assert not guard.exists()


def _sparse_summaries():
    jobs = []
    for _ in range(72):
        jobs.append(make_job(
            PbrJobKind.FORCED_SPARSE_SUMMARY,
            modes=np.array([[1000.0, 0.2, 1.0, 1.7]]), n_modes=1,
            quad=None, initial_q=None, initial_v=None,
            radiation_resistance=np.array([0.1]),
            forcing_tracks=np.full((1, 16), 1.0e-6), allowance_tracks=None,
            interval_offsets=np.array([0, 8], dtype=np.int32),
            interval_lengths=np.array([8, 8], dtype=np.int32),
            out_summary=np.zeros(10), n_intervals=2, n_drive_samples=16,
            tail_samples=16))
    return jobs


def test_spatial_workers_dispatch_native_without_outer_lock(native_lib,
                                                           monkeypatch):
    renderer = object.__new__(renderer_module.PBRPhysicalRenderer)
    renderer.native_batch = NativeBatch(native_lib)
    barrier = Barrier(2)

    def run(index):
        return render(index)

    def render(index):
        events = _pulse_inputs()[0].copy()
        events[0, 3] *= index + 1.0
        pulses = np.full((1, 512), np.nan)
        derivatives = np.full((1, 512), np.nan)
        job = make_job(
            PbrJobKind.PREPARE_IMPACT_PULSES, events=events, n_events=1,
            out_pulses=pulses, out_derivatives=derivatives, pulse_stride=512,
            n_samples=2048)
        np.testing.assert_array_equal(renderer.native_batch.run([job]), [0])
        return pulses, derivatives

    def render_channels(_renderer, _obs):
        def worker(index):
            barrier.wait()
            return render(index)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(worker, index) for index in (1, 2)]
            return [future.result() for future in futures]

    monkeypatch.setattr(renderer_module, "render_spatial_48k", render_channels)
    np.testing.assert_array_equal(
        renderer.native_batch.run(_sparse_summaries()), np.zeros(72, np.int32))
    observed = renderer._render_spatial_window(
        SimpleNamespace(_stream_span=None))
    expected = [run(1), run(2)]
    for actual, reference in zip(observed, expected):
        np.testing.assert_array_equal(actual[0], reference[0])
        np.testing.assert_array_equal(actual[1], reference[1])

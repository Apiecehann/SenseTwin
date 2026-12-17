"""Ragged listener-gain batching parity and automatic render integration."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_parallel import _BatchSpy, _fake_prepared
from test_friction_render import _bank, native_lib
from test_posed_radiation import _QZ90, _RECEIVER, _pose
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_batch, radiation_track_device, radiation_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.render import friction_batch
from sensetwin.sensors.audio.pbr_engine.render.friction_gains import (
    local_gains, materialize_window_gains, prepare_window_gains,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, active_listener,
)


@pytest.fixture(autouse=True)
def cpu_serial_reference(monkeypatch):
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    monkeypatch.setattr(
        radiation_track_device, "project_moving_surface", lambda *_a: None)


def _listener(count, *, moving=True):
    positions = np.tile(_RECEIVER, (count, 1))
    if moving:
        positions[:, 0] += 0.0001 * np.arange(count)
    quaternions = np.tile((0., 0., 0., 1.), (count, 1))
    return ListenerContext(
        SimpleNamespace(id="mic"), positions, quaternions, moving)


def _posed_bank(count, *, component_count=1):
    aperture = SurfaceAperture(
        np.zeros((1, 3)), np.ones(1), [(1000.0, 1.0)],
        lambda index, points: np.full(len(points), index + 1.0))
    blocks = tuple(np.ones((1, 1)) for _ in range(component_count))
    base = AssemblyRadiationSource(
        (aperture,) * component_count, {}, blocks, np.array([1000.0]),
        (np.zeros(1),) * component_count, (None,) * component_count, 1, 1.0)
    poses = np.tile(_pose((0.01, 0.0, 0.0), _QZ90), (count, 1))
    poses[:, 0] += 0.0001 * np.arange(count)
    source = PosedRadiationSource(base, poses)
    return replace(_bank(), radiation_source=source)


@pytest.mark.parametrize("component_count", [1, 3])
def test_ragged_window_batch_matches_serial_gains(
        monkeypatch, component_count):
    count = 18
    bank = _posed_bank(count, component_count=component_count)
    listener = _listener(count)
    original = radiation_batch.execute_window
    calls = []

    def numpy_batch(tasks, **kwargs):
        calls.append(tuple(tasks))
        return original(tasks, backend="numpy")

    monkeypatch.setattr(radiation_batch, "execute_window", numpy_batch)
    token = active_listener.set(listener)
    try:
        requests = [prepare_window_gains(bank, *span, offset, margin)
                    for span, offset, margin in (
                        ((3, 9), 0, 3), ((7, 12), 2, 2), ((10, 15), 4, 4))]
        actual = materialize_window_gains(requests)
        assert len(calls) == 1
        assert len(calls[0]) == 3 * component_count
        expected = [local_gains(bank, *span, offset, margin)
                    for span, offset, margin in (
                        ((3, 9), 0, 3), ((7, 12), 2, 2), ((10, 15), 4, 4))]
    finally:
        active_listener.reset(token)
    for value, reference, request in zip(actual, expected, requests):
        np.testing.assert_allclose(
            value[0], reference[0], rtol=3.0e-13, atol=3.0e-14)
        np.testing.assert_allclose(
            value[1], reference[1], rtol=3.0e-13, atol=3.0e-14)
        assert value[2] == reference[2] == request.window.count


def test_auto_backend_failure_is_not_silent(monkeypatch):
    count = 12
    bank = _posed_bank(count, component_count=2)
    token = active_listener.set(_listener(count))
    calls = []

    def unavailable(_tasks):
        calls.append(1)
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_warp_batch._run_window", unavailable)
    monkeypatch.setattr(radiation_batch, "_reference",
                        lambda _task: pytest.fail("auto called NumPy"))
    try:
        requests = [prepare_window_gains(bank, 2, 8, 0, 2),
                    prepare_window_gains(bank, 6, 11, 1, 3)]
        with pytest.raises(RuntimeError, match="backend=warp"):
            materialize_window_gains(requests)
        assert len(calls) == 1
    finally:
        active_listener.reset(token)


def test_one_automatic_render_chunk_submits_one_gain_batch(monkeypatch):
    prepared = replace(_fake_prepared(3), n_samples=7)
    for index, item in enumerate(prepared.sources[0].banks):
        item.bank = replace(item.bank, radiation_source=_posed_bank(
            7, component_count=index + 1).radiation_source)
    spans = ((2, 5, 3), (0, 4, 1), (4, 7, 2))
    windows = {id(item.drive): span
               for item, span in zip(prepared.sources[0].banks, spans)}
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.friction._bank_window",
        lambda _bank, drive, *_args: windows[id(drive)])
    original = radiation_batch.execute_window
    calls = []

    def numpy_batch(tasks, **kwargs):
        calls.append(tuple(tasks))
        return original(tasks, backend="numpy")

    monkeypatch.setattr(radiation_batch, "execute_window", numpy_batch)
    spy = _BatchSpy()
    token = active_listener.set(_listener(7))
    try:
        audio = np.zeros(7)
        friction_batch.render_prepared(
            SimpleNamespace(native_batch=spy), prepared, audio)
    finally:
        active_listener.reset(token)
    assert len(calls) == 1 and len(calls[0]) == 6
    assert len(spy.calls) == 1
    assert [job.data.forced_audio.n_samples for job in spy.calls[0]] == [
        3, 4, 3]
    np.testing.assert_array_equal(audio, [1., 1., 2., 2., 2., 1., 1.])


def test_fixed_listener_moving_source_uses_packed_gain_path(monkeypatch):
    bank = _posed_bank(10)
    token = active_listener.set(_listener(10, moving=False))
    expected = local_gains(bank, 2, 8, 0, 0)
    active_listener.reset(token)
    calls = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        calls.append(tasks)
        return original(tasks, backend="numpy", **kwargs)

    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    token = active_listener.set(_listener(10, moving=False))
    try:
        request = prepare_window_gains(bank, 2, 8, 0, 0)
        assert request.tasks
        assert len(calls) == 0
        actual = materialize_window_gains((request,))[0]
    finally:
        active_listener.reset(token)
    assert len(calls) == 1
    np.testing.assert_allclose(actual[0], expected[0], rtol=3.0e-13,
                               atol=3.0e-14)
    np.testing.assert_allclose(actual[1], expected[1], rtol=3.0e-13,
                               atol=3.0e-14)


def test_fixed_listener_reuses_zoh_pose_runs(monkeypatch):
    count = 1600
    original = radiation_batch.execute_window
    monkeypatch.setattr(radiation_batch, "execute_window",
                        lambda tasks, **kwargs: original(
                            tasks, **{**kwargs, "backend": "numpy"}))
    bank = _posed_bank(count)
    source = bank.radiation_source
    poses = np.repeat(source.poses[0][:1], count, axis=0)
    poses[count // 2:, 0] += 0.005
    bank = replace(bank, radiation_source=replace(source, poses=poses))
    token = active_listener.set(_listener(count, moving=False))
    try:
        expected = local_gains(bank, 0, count, 0, 0)
        request = prepare_window_gains(bank, 0, count, 0, 0)
        assert sum(len(task["times"]) for task in request.tasks) < count // 2
        actual = materialize_window_gains((request,))[0]
    finally:
        active_listener.reset(token)
    np.testing.assert_allclose(actual[0], expected[0], rtol=3.0e-13,
                               atol=3.0e-14)
    np.testing.assert_allclose(actual[1], expected[1], rtol=3.0e-13,
                               atol=3.0e-14)


def test_sparse_sampled_motion_requires_native_executor():
    bank = _posed_bank(10)
    source = bank.radiation_source
    poses = source.poses[0][:2].copy()
    poses[1, 0] += 0.005
    bank = replace(bank, radiation_source=replace(source, poses=poses))
    token = active_listener.set(_listener(10))
    try:
        request = prepare_window_gains(bank, 2, 8, 0, 2)
        with pytest.raises(RuntimeError, match="backend=native"):
            materialize_window_gains((request,))
    finally:
        active_listener.reset(token)


def test_repeated_window_batches_are_deterministic(monkeypatch):
    bank = _posed_bank(12, component_count=2)
    original = radiation_batch.execute_window
    monkeypatch.setattr(
        radiation_batch, "execute_window",
        lambda tasks, **kwargs: original(tasks, backend="numpy"))
    token = active_listener.set(_listener(12))
    try:
        first = materialize_window_gains((
            prepare_window_gains(bank, 2, 8, 0, 2),
            prepare_window_gains(bank, 6, 11, 1, 3)))
        second = materialize_window_gains((
            prepare_window_gains(bank, 2, 8, 0, 2),
            prepare_window_gains(bank, 6, 11, 1, 3)))
    finally:
        active_listener.reset(token)
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])
        assert left[2] == right[2]


def test_cuda_window_uses_one_launch_sequence_and_transfer(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    count = 14
    bank = _posed_bank(count, component_count=2)
    original = radiation_batch.execute_window
    calls = []

    def measured(tasks, **kwargs):
        values, metrics = original(tasks, return_metrics=True, **kwargs)
        calls.append(metrics)
        return values

    monkeypatch.setattr(radiation_batch, "execute_window", measured)
    token = active_listener.set(_listener(count))
    try:
        requests = [prepare_window_gains(bank, 2, 8, 0, 2),
                    prepare_window_gains(bank, 6, 12, 1, 3)]
        actual = materialize_window_gains(requests)
        assert len(calls) == 1
        assert calls[0]["backend"] == "warp"
        assert calls[0]["launch_count"] == 3
        assert calls[0]["h2d_count"] >= 1
        assert calls[0]["d2h_count"] == 1
        expected = [local_gains(bank, 2, 8, 0, 2),
                    local_gains(bank, 6, 12, 1, 3)]
    finally:
        active_listener.reset(token)
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(
            value[0] + 1j * value[1],
            reference[0] + 1j * reference[1], rtol=1.0e-12, atol=1.0e-13)


def test_session_cleanup_clears_radiation_cache(tmp_path, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.physics import radiation_batch_cache
    from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession

    calls = []
    compiled = []
    monkeypatch.setattr(radiation_batch_cache, "clear_cache",
                        lambda: calls.append(1))
    renderer = SimpleNamespace(
        _clear_compilation_cache=lambda: compiled.append(1))
    session = RenderSession(renderer, tmp_path / "x.wav", channels=1)
    session.stop()
    session.restart()
    assert calls == [1, 1]
    assert compiled == [1, 1]

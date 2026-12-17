"""Held-pose brackets retain physical checks and explicit native routing."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_gains_batch import _listener, _posed_bank
from test_native_moving_distance import _expected, _run, native_batch
from test_native_parity import native_lib
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_batch, radiation_moving_geometry_warp as moving,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.retarded_time import (
    RetardedTimeError,
)
from sensetwin.sensors.audio.pbr_engine.render import friction_batch
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch


def _zoh_problem(step=0.009974331594, hold=294):
    poses = np.zeros((2 * hold, 7))
    poses[:, 6] = 1.0
    poses[hold:, 0] = step
    track = pose_track(poses)
    times = np.arange(2 * hold) / 48_000.0
    receivers = np.tile([1.0, 0.0, 0.0], (len(times), 1))
    sampler = lambda values: np.broadcast_to(
        [1.0, 0.0, 0.0], values.shape + (3,)).copy()
    geometry = _TrackGeometry(track, times, receivers, 48_000.0)
    return np.zeros((1, 3)), receivers, times, sampler, geometry


def _zoh_task(step=0.009974331594, hold=294):
    points, receivers, times, sampler, geometry = _zoh_problem(step, hold)
    return dict(
        frequencies=np.array([180.0, 720.0]), weights=np.ones(1),
        modes=np.ones((2, 1), dtype=complex), points=points, times=times,
        receiver_track=receivers, receiver_at=sampler, sample_rate=48_000.0,
        track_geometry=geometry)


def _reference(task):
    return radiation_batch._reference(radiation_batch._normalize(task))


def test_zoh_step_is_not_a_physical_supersonic_rejection():
    geometry = _zoh_problem()[-1]
    translation, rotation = geometry.motion_speeds
    assert translation == pytest.approx(1.6284623010612245)
    assert rotation == 0.0
    assert translation / C_AIR < 1.0
    assert geometry.bracket_bound[0] > 1.0


def test_zoh_batch_uses_explicit_cpu_reference(monkeypatch):
    task = _zoh_task()
    expected = _reference(task)

    def forbidden(_tasks):
        pytest.fail("unsupported Warp bracket reached device execution")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_warp_batch._run_window", forbidden)
    actual, metrics = radiation_batch.execute_window(
        [task], backend="numpy", return_metrics=True)
    assert metrics["backend"] == "numpy"
    assert metrics["launch_count"] == metrics["h2d_count"] == 0
    np.testing.assert_array_equal(actual[0], expected)


def test_zoh_auto_uses_native_without_warp(native_batch, monkeypatch):
    task = _zoh_task()
    expected = _reference(task)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_warp_batch._run_window",
        lambda _tasks: pytest.fail("all-native batch reached Warp"))
    with moving.native_batch_scope(native_batch):
        actual, metrics = radiation_batch.execute_window(
            [task], backend="auto", return_metrics=True)
    assert metrics["backend"] == "native"
    assert metrics["native_tasks"] == 1
    np.testing.assert_allclose(actual[0], expected, rtol=3e-13, atol=3e-14)


def test_explicit_warp_backend_reports_unsupported_bracket():
    with pytest.raises(RuntimeError, match="subsonic root bracket"):
        radiation_batch.execute_window([_zoh_task()], backend="warp")


@pytest.mark.parametrize("backend", ["numpy", "auto"])
def test_real_supersonic_motion_is_still_rejected(backend):
    task = _zoh_task(step=12.0, hold=1)
    with pytest.raises(ValueError, match="real supersonic source"):
        radiation_batch.execute_window([task], backend=backend)


def test_zoh_fallback_accumulates_output_once_without_mutating_inputs(
        native_batch, monkeypatch):
    task = _zoh_task()
    expected = _reference(task)
    output = np.full(expected.shape, 1.0 - 2.0j)
    task["output"] = output
    arrays = {name: task[name].copy() for name in (
        "points", "times", "receiver_track", "weights", "modes")}
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_warp_batch._run_window",
        lambda _tasks: pytest.fail("unsupported bracket reached Warp"))
    with moving.native_batch_scope(native_batch):
        radiation_batch.execute_window([task], backend="auto")
    np.testing.assert_array_equal(output, 1.0 - 2.0j + expected)
    for name, before in arrays.items():
        np.testing.assert_array_equal(task[name], before)


def test_native_zoh_job_matches_cpu_without_flags(native_batch):
    problem = _zoh_problem()
    actual, flags = _run(native_batch, problem, sample_rate=48_000.0)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(
        actual, _expected(problem, 48_000.0), rtol=3e-13, atol=3e-14)


def test_supersonic_native_plan_falls_back_to_rejecting_cpu_solver():
    problem = _zoh_problem(step=12.0, hold=1)
    with moving.native_batch_scope(object()):
        plan = moving.prepare_moving_distance(
            *problem[:4], 48_000.0, problem[4])
    assert plan is None
    with pytest.raises(RetardedTimeError, match="subsonic"):
        moving.dispatch_moving_distance(*problem[:4], 48_000.0, problem[4])


def test_zoh_gain_fallback_preserves_native_audio_energy_and_state(
        native_lib, monkeypatch):
    count = 588
    bank = _posed_bank(count)
    poses = _zoh_problem()[-1].pose
    source = replace(bank.radiation_source, poses=(poses,))
    bank = replace(bank, radiation_source=source)
    item = SimpleNamespace(
        group="g", members=("m",), bank=bank,
        drive=np.ones((1, count)), start=0)
    prepared = SimpleNamespace(
        sources=(SimpleNamespace(banks=(item,)),), n_samples=count)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.render.friction._bank_window",
        lambda *_args: (0, count, 0))
    original = radiation_batch.execute_window

    def render(backend):
        monkeypatch.setattr(
            radiation_batch, "execute_window",
            lambda tasks, **kwargs: original(tasks, backend=backend))
        renderer = SimpleNamespace(
            native_batch=NativeBatch(native_lib), modal_state={})
        audio = np.zeros(count)
        with moving.native_batch_scope(renderer.native_batch):
            friction_batch.render_prepared(renderer, prepared, audio)
        return audio, renderer.modal_state

    token = active_listener.set(_listener(count))
    try:
        fallback, fallback_state = render("auto")
        expected, expected_state = render("numpy")
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(fallback, expected)
    assert np.sum(fallback * fallback) > 0.0
    assert fallback_state.keys() == expected_state.keys()
    for key in fallback_state:
        for actual, wanted in zip(fallback_state[key], expected_state[key]):
            np.testing.assert_array_equal(actual, wanted)

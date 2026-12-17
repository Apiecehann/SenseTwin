"""Analytic, launch-count and bounded-memory contracts for ragged windows."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_batch, radiation_budget, radiation_device,
    radiation_geometry_warp,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.radiation_kernel import (
    ABSOLUTE_PHASE, propagation_kernel,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def _projection(nodes, samples, frequencies, rows, seed, kind="frequency"):
    rng = np.random.default_rng(seed)
    return dict(
        frequencies=np.asarray(frequencies, dtype=np.float64),
        weights=rng.uniform(0.01, 0.2, nodes),
        modes=rng.normal(size=(rows, nodes))
        + 1j * rng.normal(size=(rows, nodes)), mode_kind=kind)


def _direct(nodes=67, samples=5, seed=3):
    rng = np.random.default_rng(seed)
    task = _projection(nodes, samples, [180.0, 720.0], 3, seed, "shared")
    task["distances"] = rng.uniform(0.2, 2.0, (samples, nodes))
    return task


def _static(nodes=65, samples=4, seed=5):
    rng = np.random.default_rng(seed)
    task = _projection(nodes, samples, [210.0, 470.0], 2, seed)
    task["points"] = rng.normal(scale=0.03, size=(nodes, 3))
    receiver = np.array([0.3, 0.2, 0.4]) + np.column_stack((
        0.0001 * np.arange(samples), np.zeros(samples), np.zeros(samples)))
    task["receiver_track"] = receiver
    task["times"] = np.arange(samples) / 1000.0
    task["sample_rate"] = 1000.0
    return task


def _moving(nodes=66, samples=4, seed=8):
    rng = np.random.default_rng(seed)
    task = _projection(nodes, samples, [180.0, 360.0], 2, seed)
    task["points"] = rng.normal(scale=0.02, size=(nodes, 3))
    times = np.arange(samples) / 1000.0
    receiver = np.column_stack((0.4 + 0.1 * times, np.full(samples, 0.2),
                                np.full(samples, 0.3)))
    poses = np.tile(np.array([0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                    (samples, 1))
    task.update(times=times, receiver_track=receiver, sample_rate=1000.0,
                track_geometry=_TrackGeometry(
                    pose_track(poses), times, receiver, 1000.0))
    return task


def _zoh_moving(delta=0.01745, hold=64, count=128):
    times = np.arange(count) / 48000.0
    receiver = np.broadcast_to([0.4, 0.2, 0.3], (count, 3))
    poses = np.zeros((count, 7))
    poses[:, 6] = 1.0
    poses[hold:, 0] = delta
    task = _projection(3, count, [180.0, 360.0], 2, 81)
    task.update(
        points=np.zeros((3, 3)), times=times, receiver_track=receiver,
        sample_rate=48000.0,
        track_geometry=_TrackGeometry(
            pose_track(poses), times, receiver, 48000.0))
    return task


def _reference(task):
    if "distances" in task:
        distance = task["distances"]
    else:
        distance = np.linalg.norm(
            task["points"][:, None, :]
            - task["receiver_track"][None, :, :], axis=-1).T
        if task.get("track_geometry") is not None:
            distance = radiation_geometry_warp.cpu_tracked_distance(
                task["points"], task["receiver_track"], task["times"],
                lambda values: task["receiver_track"], task["sample_rate"],
                task["track_geometry"]).T
    kernel = propagation_kernel(
        distance[None], task["frequencies"][:, None, None], ABSOLUTE_PHASE)
    weighted = kernel * task["weights"][None, None, :]
    if task["mode_kind"] == "frequency":
        return np.einsum("fn,ftn->ft", task["modes"], weighted)
    return np.einsum("rn,ftn->ftr", task["modes"], weighted)


def test_numpy_analytic_absolute_phase_and_output_accumulation():
    task = _direct(nodes=3, samples=2)
    task["distances"] = np.array([[0.5, 1.0, 2.0], [0.75, 1.25, 2.5]])
    task["frequencies"] = np.array([100.0])
    task["weights"] = np.array([2.0, 3.0, 4.0])
    task["modes"] = np.array([[1.0 + 1.0j, 2.0 - 1.0j, 0.5j]])
    task["mode_kind"] = "frequency"
    expected = _reference(task)
    out = np.full(expected.shape, 1.0 - 2.0j)
    task["output"] = out
    values = radiation_batch.execute_window([task], backend="numpy")
    np.testing.assert_allclose(values[0], expected, rtol=3e-15, atol=3e-15)
    np.testing.assert_allclose(out, 1.0 - 2.0j + expected,
                               rtol=3e-15, atol=3e-15)


@pytest.mark.parametrize("factory", [_direct, _static, _moving])
def test_warp_matches_analytic_or_cpu_reference(cuda_runtime, factory):
    task = factory()
    expected = _reference(task)
    actual = radiation_batch.execute_window([task], backend="warp")[0]
    assert actual.dtype == np.complex128
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_ragged_window_has_three_launches_two_uploads_one_copy(
        cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    tasks = [_direct(67, 5, 1), _static(65, 4, 2), _moving(66, 4, 3)]
    expected = [_reference(task) for task in tasks]
    launches, uploads, copies = [], [], []
    original_launch = warp.launch
    original_to = torch.Tensor.to
    original_cpu = torch.Tensor.cpu

    def launch(kernel, **kwargs):
        launches.append(kernel.key)
        return original_launch(kernel, **kwargs)

    def to(tensor, *args, **kwargs):
        if kwargs.get("device") == torch.device("cuda", 0):
            uploads.append(1)
        return original_to(tensor, *args, **kwargs)

    def cpu(tensor, *args, **kwargs):
        copies.append(1)
        return original_cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(warp, "launch", launch)
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    actual, metrics = radiation_batch.execute_window(
        tasks, backend="warp", return_metrics=True)
    assert len(launches) == metrics["launch_count"] == 3
    assert len(uploads) == metrics["h2d_count"] == 2
    assert len(copies) == metrics["d2h_count"] == 1
    assert launches[0].endswith("prepare_geometry")
    assert launches[1].endswith("accumulate_partials")
    assert launches[2].endswith("reduce_partials")
    for value, reference in zip(actual, expected):
        np.testing.assert_allclose(value, reference, rtol=3e-13, atol=3e-14)


def test_direct_window_uses_two_launches_and_is_bitwise_deterministic(
        cuda_runtime, monkeypatch):
    _, warp = cuda_runtime
    tasks = [_direct(130, 7, 4), _direct(67, 5, 5)]
    launches = []
    original = warp.launch

    def launch(kernel, **kwargs):
        launches.append(kernel.key)
        return original(kernel, **kwargs)

    monkeypatch.setattr(warp, "launch", launch)
    first = radiation_batch.execute_window(tasks, backend="warp")
    second = radiation_batch.execute_window(tasks, backend="warp")
    assert len(launches) == 4
    for left, right in zip(first, second):
        np.testing.assert_array_equal(left, right)


def test_budget_rejects_before_runtime_or_device_allocation(monkeypatch):
    task = _direct()
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 1)
    monkeypatch.setattr(
        radiation_device, "_load_runtime",
        lambda: pytest.fail("runtime loaded after budget rejection"))
    with pytest.raises(RuntimeError, match="budget exceeded"):
        radiation_batch.execute_window([task], backend="warp")


def test_memory_and_launch_count_are_bounded_across_ragged_scaling(
        cuda_runtime):
    small = [_direct(16, 4, 10 + index) for index in range(16)]
    large = [_direct(64, 16, 30 + index) for index in range(4)]
    _, small_metrics = radiation_batch.execute_window(
        small, backend="warp", return_metrics=True)
    _, large_metrics = radiation_batch.execute_window(
        large, backend="warp", return_metrics=True)
    assert small_metrics["launch_count"] == large_metrics["launch_count"] == 2
    assert large_metrics["device_bytes"] < 4 * small_metrics["device_bytes"]
    assert large_metrics["host_bytes"] < 4 * small_metrics["host_bytes"]
    assert large_metrics["device_bytes"] < 2 * 1024**2


def test_auto_failure_is_diagnostic_and_never_calls_numpy(monkeypatch):
    task = _static()
    task["name"] = "source:static/mic:mic-a"

    def unavailable():
        raise RuntimeError("device radiation projection requires CUDA")

    monkeypatch.setattr(radiation_device, "_load_runtime", unavailable)
    original_reference = radiation_batch._reference
    monkeypatch.setattr(radiation_batch, "_reference",
                        lambda _task: pytest.fail("auto called NumPy"))
    with pytest.raises(RuntimeError) as caught:
        radiation_batch.execute_window([task], backend="auto")
    message = str(caught.value)
    for field in ("backend=warp", "source:static/mic:mic-a", "window=",
                  "original_error", "requires CUDA"):
        assert field in message
    monkeypatch.setattr(radiation_batch, "_reference", original_reference)
    actual = radiation_batch.execute_window([task], backend="numpy")[0]
    np.testing.assert_allclose(actual, _reference(task),
                               rtol=3e-13, atol=3e-14)


def test_auto_budget_failure_is_diagnostic_and_never_calls_numpy(monkeypatch):
    task = _static()
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 1)
    monkeypatch.setattr(radiation_batch, "_reference",
                        lambda _task: pytest.fail("budget failure used NumPy"))
    with pytest.raises(RuntimeError) as caught:
        radiation_batch.execute_window([task], backend="auto")
    message = str(caught.value)
    for field in ("backend=warp", "device=cuda", "budget=", "reason="):
        assert field in message


def test_auto_uses_native_for_only_unsupported_brackets(monkeypatch):
    moving = _moving(nodes=5, samples=3)
    static = _static(nodes=4, samples=2)
    monkeypatch.setattr(radiation_batch, "_bracket_ratio", lambda _g: 2.0)
    distance = np.linspace(0.2, 1.0, 15).reshape(3, 5)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_batch_native.native_distance", lambda _task: distance)

    def warp(tasks):
        return ([radiation_batch._reference(task) for task in tasks],
                dict(launch_count=1, h2d_count=1, d2h_count=1))

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_warp_batch._run_window", warp)
    values, metrics = radiation_batch.execute_window(
        [static, moving], return_metrics=True)
    np.testing.assert_allclose(values[0], _reference(static),
                               rtol=3e-13, atol=3e-14)
    normalized = radiation_batch._normalize(moving)
    expected = radiation_batch._reference(normalized, distance)
    np.testing.assert_allclose(values[1], expected, rtol=3e-13, atol=3e-14)
    assert metrics["backend"] == "warp"
    assert metrics["native_tasks"] == 1


def test_explicit_warp_still_rejects_supersonic_bracket(monkeypatch):
    task = _moving()
    monkeypatch.setattr(radiation_batch, "_bracket_ratio", lambda _g: 2.0)
    with pytest.raises(RuntimeError, match="subsonic root bracket"):
        radiation_batch.execute_window([task], backend="warp")


def test_auto_native_unavailable_is_diagnostic(monkeypatch):
    task = _moving()
    task["name"] = "source:zoh/component:0/mic:mic-a"
    monkeypatch.setattr(radiation_batch, "_bracket_ratio", lambda _g: 2.0)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_batch_native.native_distance", lambda _task: None)
    monkeypatch.setattr(radiation_batch, "_reference",
                        lambda _task: pytest.fail("auto called NumPy"))
    with pytest.raises(RuntimeError) as caught:
        radiation_batch.execute_window([task], backend="auto")
    message = str(caught.value)
    for field in ("backend=native", "source:zoh/component:0/mic:mic-a",
                  "window=", "native executor unavailable"):
        assert field in message


def test_zoh_pose_speed_uses_control_run_duration(monkeypatch):
    task = _zoh_moving()
    monkeypatch.setattr(radiation_batch, "_reference", lambda _task: None)
    _values, metrics = radiation_batch.execute_window(
        [task], backend="numpy", return_metrics=True)
    assert metrics["zoh_source_tasks"] == 1
    assert 13.0 < metrics["max_source_speed"] < 14.0


def test_true_supersonic_source_motion_hard_fails(monkeypatch):
    task = _zoh_moving(delta=0.01, hold=1, count=2)
    task["name"] = "source:42/component:7/mic:mic-a"

    def forbidden(_task):
        raise AssertionError("supersonic source reached a backend")

    monkeypatch.setattr(radiation_batch, "_reference", forbidden)
    with pytest.raises(ValueError) as caught:
        radiation_batch.execute_window([task], backend="numpy")
    message = str(caught.value)
    for field in ("real supersonic source", "source:42/component:7/mic:mic-a",
                  "samples=[0,1]", "time_s=", "pose_delta=", "dt=",
                  "1/sample_rate", "speed=480", "limit=343"):
        assert field in message


def test_supersonic_microphone_motion_hard_fails(monkeypatch):
    task = _static(nodes=3, samples=2)
    task["receiver_track"] = np.array([[0.3, 0.2, 0.4],
                                       [0.31, 0.2, 0.4]])
    task["times"] = np.arange(2) / 48000.0
    task["sample_rate"] = 48000.0
    task["name"] = "source:static/mic:mic-fast"

    def forbidden(_task):
        raise AssertionError("supersonic microphone reached a backend")

    monkeypatch.setattr(radiation_batch, "_reference", forbidden)
    with pytest.raises(ValueError) as caught:
        radiation_batch.execute_window([task], backend="numpy")
    message = str(caught.value)
    for field in ("real supersonic microphone", "mic:mic-fast",
                  "samples=[0,1]", "pose_delta=", "dt=2.08333333333e-05",
                  "speed=480", "limit=343"):
        assert field in message


def test_nonfinite_or_invalid_pose_boundary_hard_fails(monkeypatch):
    task = _zoh_moving()
    task["track_geometry"].pose = task["track_geometry"].pose.copy()
    task["track_geometry"].pose[0, 6] = 2.0
    with pytest.raises(ValueError, match="unit norm"):
        radiation_batch.execute_window([task], backend="numpy")
    task = _zoh_moving()
    task["receiver_track"] = task["receiver_track"].copy()
    task["receiver_track"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        radiation_batch.execute_window([task], backend="numpy")


def test_empty_window_and_metadata(cuda_runtime):
    values, metrics = radiation_batch.execute_window(
        [], backend="warp", return_metrics=True)
    assert values == []
    assert metrics["launch_count"] == metrics["h2d_count"] == 0
    task = _direct()
    task["name"] = "receiver-a"
    _, metrics = radiation_batch.execute_window(
        [task], backend="warp", return_metrics=True)
    assert metrics["tasks"] == [dict(name="receiver-a", shape=(2, 5, 3))]

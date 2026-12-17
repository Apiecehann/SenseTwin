"""CUDA pinned-drain, parity, and graph contracts for acoustic pairs."""
from __future__ import annotations

from dataclasses import astuple
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from sensetwin.sim.backends import newton_contact_accumulator as module
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)


def _array(values, dtype, device):
    return wp.array(np.asarray(values), dtype=dtype, device=device)


def _model(device):
    return SimpleNamespace(
        shape_body=_array([0, 1, 2, 3], wp.int32, device),
        shape_world=_array([7, 7, 7, 7], wp.int32, device),
    )


def _state(device):
    poses = [[0, 0, 0, 1, 0, 0, 0]] * 4
    velocities = [[0, 0, 3, 0, 0, 2]] + [[0] * 6 for _ in range(3)]
    return SimpleNamespace(
        body_q=_array(poses, wp.transform, device),
        body_qd=_array(velocities, wp.spatial_vector, device),
    )


def _contacts(device, rows):
    size = 4
    shapes = np.full((size, 2), -1, dtype=np.int32)
    normals = np.zeros((size, 3), dtype=np.float32)
    normals[:, 2] = -1
    forces = np.zeros((size, 6), dtype=np.float32)
    points = np.zeros((size, 3), dtype=np.float32)
    for i, (a, b, reverse) in enumerate(rows):
        shapes[i], normals[i], forces[i] = _row_values(a, b, reverse)
        points[i, 0] = 1
    return SimpleNamespace(
        rigid_contact_max=size,
        rigid_contact_count=_array([len(rows)], wp.int32, device),
        rigid_contact_shape0=_array(shapes[:, 0], wp.int32, device),
        rigid_contact_shape1=_array(shapes[:, 1], wp.int32, device),
        rigid_contact_point0=_array(points, wp.vec3, device),
        rigid_contact_point1=_array(points, wp.vec3, device),
        rigid_contact_normal=_array(normals, wp.vec3, device),
        force=_array(forces, wp.spatial_vector, device),
    )


def _row_values(a, b, reverse):
    if reverse:
        return (b, a), (0, 0, 1), (-2, -4, -10, 0, 0, 0)
    return (a, b), (0, 0, -1), (2, 4, 10, 0, 0, 0)


def _accumulator(device):
    accumulator = PairAcousticAccumulator(device, 4)
    accumulator.bind(_model(device))
    return accumulator


def _run_scenario(device):
    accumulator = _accumulator(device)
    state = _state(device)
    accumulator.capture(_contacts(device, [(0, 1, True)]), state, 0, 0.1)
    accumulator.capture(_contacts(device, []), state, 2, 0.1)
    accumulator.capture(_contacts(device, [(0, 1, False), (2, 3, False)]),
                        state, 5, 0.1)
    drain = accumulator.read_summary(0.3)
    accumulator.close()
    return drain


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_staging_drain_uses_schema_v4_kernels_and_fields(monkeypatch):
    accumulator = _accumulator("cuda:0")
    accumulator._arrays["occupancy_word_7"].fill_(19)
    accumulator._run_arrays["peak_substep_normal_impulse_ns"].fill_(2.5)
    accumulator._run_arrays["rise_normal_impulse_ns"].fill_(3.5)
    accumulator._run_arrays["peak_normal_force_n"].fill_(12.9)
    accumulator._drain_arrays["impact_run_count"].fill_(1)
    staging = accumulator._staging
    accumulator._drain_arrays["dropped_impact_runs"].fill_(13)
    accumulator._drain_arrays["invalid_contact_normals"].fill_(2)
    staging.host_arrays["dropped_impact_runs"].fill(19)
    launches = []
    original_launch = wp.launch

    def launch(kernel, **kwargs):
        launches.append(kernel)
        return original_launch(kernel, **kwargs)

    monkeypatch.setattr(wp, "launch", launch)
    views = staging.drain(
        accumulator._arrays, accumulator._drain_arrays,
        wp.get_stream(accumulator.device),
        accumulator._run_arrays,
    )
    assert launches == [module.kernels.pack_pair_summary,
                        module.kernels.pack_pair_impact_runs]
    assert set(module.kernels.PAIR_FIELDS) <= views.keys()
    assert "run_sample" not in views
    assert "run_sample" not in staging.device_arrays
    assert np.all(views["occupancy_word_7"] == 19)
    assert views["run_peak_substep_normal_impulse_ns"][0] == 2.5
    assert views["run_rise_normal_impulse_ns"][0] == 3.5
    assert views["run_peak_normal_force_n"][0] == 12.9
    assert views["dropped_impact_runs"][0] == 13
    assert views["invalid_contact_normals"][0] == 2
    accumulator.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_cuda_matches_cpu_field_for_field():
    assert astuple(_run_scenario("cuda:0")) == astuple(_run_scenario("cpu"))


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_cuda_drain_uses_one_pinned_copy_and_one_stream_sync(monkeypatch):
    accumulator = _accumulator("cuda:0")
    accumulator.capture(_contacts("cuda:0", [(0, 1, False)]),
                        _state("cuda:0"), 0, 0.1)
    staging = accumulator._staging
    copies, syncs, drains = [], [], []
    original_copy = staging._torch.Tensor.copy_
    original_sync = wp.synchronize_stream
    original_drain = staging.drain

    def drain(*args):
        drains.append(args)
        return original_drain(*args)

    monkeypatch.setattr(staging, "drain", drain)

    def copy(tensor, source, *args, **kwargs):
        if tensor is staging.host_buffer:
            assert kwargs.get("non_blocking") is True
            copies.append(source)
        return original_copy(tensor, source, *args, **kwargs)

    def synchronize(stream):
        assert len(copies) == 1
        syncs.append(stream)
        return original_sync(stream)

    def forbidden_cpu(_array):
        raise AssertionError("CUDA drain used direct per-buffer copies")

    monkeypatch.setattr(staging._torch.Tensor, "copy_", copy)
    monkeypatch.setattr(wp, "synchronize_stream", synchronize)
    monkeypatch.setattr(module, "_cpu", forbidden_cpu)
    drain = accumulator.read_summary()
    assert staging.host_buffer.is_pinned()
    assert len(drains) == 1
    assert len(copies) == 1 and len(syncs) == 1
    assert len(drain.summaries) == 1
    accumulator.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_graph_capture_and_replay_exclude_copy_sync_and_python(monkeypatch):
    accumulator = _accumulator("cuda:0")
    contacts = _contacts("cuda:0", [(0, 1, False)])
    state = _state("cuda:0")
    accumulator.capture(contacts, state, 0, 0.1)
    wp.synchronize()
    accumulator.reset()
    stream = wp.Stream(device=accumulator.device)
    launches, copies, syncs = [], [], []
    original_launch = wp.launch
    original_sync = wp.synchronize_stream
    staging = accumulator._staging
    original_copy = staging._torch.Tensor.copy_

    def launch(kernel, **kwargs):
        launches.append(kernel.__name__)
        return original_launch(kernel, **kwargs)

    def copy(tensor, source, *args, **kwargs):
        if tensor is staging.host_buffer:
            copies.append(source)
        return original_copy(tensor, source, *args, **kwargs)

    def synchronize(current):
        syncs.append(current)
        return original_sync(current)

    monkeypatch.setattr(wp, "launch", launch)
    monkeypatch.setattr(wp, "synchronize_stream", synchronize)
    monkeypatch.setattr(staging._torch.Tensor, "copy_", copy)
    with wp.ScopedStream(stream):
        wp.capture_begin(
            device=accumulator.device, stream=stream, force_module_load=False)
        accumulator.capture(contacts, state, None, 0.1)
        with pytest.raises(RuntimeError, match="drain cannot run"):
            accumulator.read_summary()
        graph = wp.capture_end(device=accumulator.device, stream=stream)
    assert launches == [
        "begin_pair_capture", "accumulate_pair_rows", "finish_pair_capture"]
    assert copies == [] and syncs == []

    def forbidden(*args, **kwargs):
        raise AssertionError("graph replay entered Python capture code")

    monkeypatch.setattr(accumulator, "capture", forbidden)
    monkeypatch.setattr(wp, "launch", forbidden)
    with wp.ScopedStream(stream):
        wp.capture_launch(graph, stream=stream)
        wp.capture_launch(graph, stream=stream)
        monkeypatch.setattr(wp, "launch", original_launch)
        drain = accumulator.read_summary()
    summary = drain.summaries[0]
    assert drain.substep_count == 2
    assert (drain.first_sequence, drain.last_sequence) == (1, 2)
    assert drain.duration_s == pytest.approx(0.2)
    assert summary.occupied_substeps == 2
    assert summary.first_occupied_substep == 0
    assert summary.last_occupied_substep == 1
    assert summary.longest_absent_substeps == 0
    assert summary.normal_impulse_ns == pytest.approx(2.0)
    assert len(drain.impact_runs) == 1
    assert drain.impact_runs[0].first_positive_substep == 0
    assert drain.impact_runs[0].peak_substep_index == 0
    assert len(copies) == 1 and len(syncs) == 1
    accumulator.close()


@pytest.mark.skipif(not wp.get_cuda_devices(), reason="CUDA device required")
def test_multi_node_graph_replay_and_reset_keep_device_clock(monkeypatch):
    accumulator = _accumulator("cuda:0")
    contacts = _contacts("cuda:0", [(0, 1, False)])
    state = _state("cuda:0")
    accumulator.capture(contacts, state, dt=0.1)
    wp.synchronize()
    accumulator.reset()
    wp.synchronize()
    stream = wp.Stream(device=accumulator.device)
    clocks = []
    original_launch = wp.launch

    def launch(kernel, **kwargs):
        if kernel.__name__ == "begin_pair_capture":
            clocks.append(kwargs["inputs"][2])
        return original_launch(kernel, **kwargs)

    monkeypatch.setattr(wp, "launch", launch)
    with wp.ScopedStream(stream):
        wp.capture_begin(
            device=accumulator.device, stream=stream, force_module_load=False)
        for _ in range(4):
            accumulator.capture(contacts, state, dt=0.1)
        graph = wp.capture_end(device=accumulator.device, stream=stream)
    assert clocks == [-1, -1, -1, -1]

    def replay_twice():
        with wp.ScopedStream(stream):
            wp.capture_launch(graph, stream=stream)
            wp.capture_launch(graph, stream=stream)
            return accumulator.read_summary()

    for restart in ("drain", "reset"):
        if restart == "reset":
            with wp.ScopedStream(stream):
                wp.capture_launch(graph, stream=stream)
                wp.capture_launch(graph, stream=stream)
                accumulator.reset()
        drain = replay_twice()
        assert drain.substep_count == 8
        assert (drain.first_sequence, drain.last_sequence) == (1, 8)
        assert drain.duration_s == pytest.approx(0.8)
        summary = drain.summaries[0]
        assert summary.occupied_substeps == 8
        assert summary.first_occupied_substep == 0
        assert summary.last_occupied_substep == 7
        assert summary.longest_absent_substeps == 0
        assert summary.normal_impulse_ns == pytest.approx(8.0)
        assert len(drain.impact_runs) == 1
        assert drain.impact_runs[0].first_positive_substep == 0
        assert drain.impact_runs[0].peak_substep_index == 0
        assert drain.impact_runs[0].peak_normal_force_n == pytest.approx(10.0)
    accumulator.close()

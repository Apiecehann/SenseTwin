"""Focused validation of the Warp 1.17 APIC/Torch bridge."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import torch
import warp as wp

from sensetwin.sim.backends.apic_torch import (
    LoadedGraph,
    LiveGraph,
    TensorLayout,
    wrap,
)

pytestmark = [
    pytest.mark.skipif(
        wp.__version__ != "1.17.0",
        reason="APIC bridge tests require Warp 1.17.0",
    ),
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA is required"
    ),
    pytest.mark.filterwarnings(
        "ignore:Synchronization debug mode is a prototype feature"
    ),
]
N = 16
RTOL = 1e-12
ATOL = 1e-12


@wp.kernel
def copy_strided(
    src: wp.array2d[wp.float64], dst: wp.array2d[wp.float64]
):
    i, j = wp.tid()
    dst[i, j] = src[i, j]


@wp.kernel
def add_one(x: wp.array[wp.float64]):
    i = wp.tid()
    x[i] = x[i] + wp.float64(1.0)


@wp.kernel
def copy_with_scratch(
    src: wp.array2d[wp.float64],
    scratch: wp.array[wp.float64],
    dst: wp.array2d[wp.float64],
):
    i, j = wp.tid()
    dst[i, j] = src[i, j] + scratch[i]


@pytest.fixture(scope="module", autouse=True)
def runtime():
    wp.init()
    wp.load_module(device="cuda:0")
    print("VERSIONS", wp.__version__, torch.__version__)


def _state():
    storage = torch.arange(
        (N + 2) * 12, dtype=torch.float64, device="cuda:0"
    )
    storage = storage.reshape(N + 2, 12)
    return storage, storage[1:-1, 0:6:2], storage[1:-1, 6:12:2]


def _layout(wrapped):
    return TensorLayout(
        dtype=wrapped.dtype,
        shape=tuple(wrapped.shape),
        strides=tuple(wrapped.strides),
        storage_offset_bytes=wrapped.ptr - wrapped._storage_base_ptr,
        storage_nbytes=wrapped._storage_nbytes,
    )


def _capture(pos_w, vel_w, *, reset_scratch=False):
    def body():
        scratch = (
            wp.zeros(N, dtype=wp.float64, device="cuda:0")
            if reset_scratch
            else wp.empty(N, dtype=wp.float64, device="cuda:0")
        )
        wp.launch(add_one, dim=N, inputs=[scratch], device="cuda:0")
        wp.launch(
            copy_with_scratch,
            dim=(N, 3),
            inputs=[pos_w, scratch, vel_w],
            device="cuda:0",
        )

    return LiveGraph(body)


def _forbid_sync(monkeypatch, graph=None):
    def forbidden(*args, **kwargs):
        raise AssertionError("host synchronization or native param copy")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setattr(wp, "synchronize_device", forbidden)
    monkeypatch.setattr(torch.Tensor, "cpu", forbidden)
    monkeypatch.setattr(torch.Tensor, "numpy", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    if graph is not None:
        monkeypatch.setattr(graph, "set_param", forbidden)
        monkeypatch.setattr(graph, "get_param", forbidden)
    torch.cuda.set_sync_debug_mode("error")


def _assert_state(pos, vel, expected=None):
    source = pos.cpu().numpy()
    if expected is None:
        expected = source.copy()
    np.testing.assert_allclose(
        vel.cpu().numpy(), expected, rtol=RTOL, atol=ATOL
    )


def test_wrap_preserves_view_and_allocation_bounds():
    storage, pos, vel = _state()
    pos_w = wrap(pos)
    vel_w = wrap(vel)
    assert pos_w.ptr == pos.data_ptr()
    assert pos_w.shape == (N, 3)
    assert pos_w.strides == (12 * 8, 2 * 8)
    assert pos_w._storage_base_ptr == storage.data_ptr()
    assert pos_w._storage_nbytes == storage.numel() * 8
    graph = _capture(pos_w, vel_w).graph
    capture = graph._apic_capture
    pos_region, pos_offset = capture.track_array(pos_w)
    vel_region, vel_offset = capture.track_array(vel_w)
    assert pos_region == vel_region
    assert pos_offset == pos.data_ptr() - storage.data_ptr()
    assert vel_offset == vel.data_ptr() - storage.data_ptr()
    region = next(
        entry for entry in capture._regions.values()
        if entry[0] == pos_region
    )
    assert region[2] == storage.numel() * 8


def test_cpu_apic_reference_matches_numpy():
    source = np.arange(N * 3, dtype=np.float64).reshape(N, 3) * 0.25
    expected = source.copy()
    src = wp.array(source, dtype=wp.float64, device="cpu")
    dst = wp.zeros((N, 3), dtype=wp.float64, device="cpu")
    with wp.ScopedCapture(device="cpu", apic=True) as capture:
        wp.launch(
            copy_strided, dim=(N, 3), inputs=[src, dst], device="cpu"
        )
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(
        dst.numpy(), expected, rtol=RTOL, atol=ATOL
    )


def test_live_replay_mutation_reset_and_lifetime(monkeypatch):
    _, pos, vel = _state()
    torch.cuda.synchronize()
    pos_w, vel_w = wrap(pos), wrap(vel)
    live = _capture(pos_w, vel_w)
    with torch.cuda.stream(live.torch_stream):
        pos.add_(0.125)
    live.replay()
    torch.cuda.synchronize()
    baseline = vel.cpu().numpy() - pos.cpu().numpy()
    assert np.allclose(baseline, baseline.flat[0])
    pointers = (pos_w.ptr, vel_w.ptr)
    scratch_ptr = next(
        region[1]
        for region in live.graph._apic_capture._regions.values()
        if region[3]._apic_capture_origin is not None
    )
    gc.collect()
    with monkeypatch.context() as patch:
        _forbid_sync(patch)
        with torch.cuda.stream(live.torch_stream):
            for _ in range(5):
                pos.add_(0.5)
                live.replay()
            vel.zero_()
            live.replay()
    torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    _assert_state(pos, vel, pos.cpu().numpy() + baseline + 6.0)
    assert (pos_w.ptr, vel_w.ptr) == pointers
    regions = live.graph._apic_capture._regions.values()
    assert scratch_ptr in {region[1] for region in regions}
    live.close()


def test_loaded_d2d_roundtrip_without_host_sync(tmp_path, monkeypatch):
    _, pos, vel = _state()
    torch.cuda.synchronize()
    pos_w, vel_w = wrap(pos), wrap(vel)
    live = _capture(pos_w, vel_w, reset_scratch=True)
    path = str(Path(tmp_path) / "state")
    wp.capture_save(
        live.graph,
        path,
        inputs={"positions": pos_w, "velocities": vel_w},
        outputs={"positions": pos_w, "velocities": vel_w},
    )
    layouts = {
        "positions": _layout(pos_w),
        "velocities": _layout(vel_w),
    }
    loaded = LoadedGraph(
        path, {"positions": pos, "velocities": vel}, layouts
    )
    pos_alias = loaded.tensors["positions"].alias
    vel_alias = loaded.tensors["velocities"].alias
    assert pos_alias.shape == pos.shape
    assert pos_alias.stride() == pos.stride()
    base = loaded.graph.get_param_ptr("positions")
    storage_ptr = pos.untyped_storage().data_ptr()
    assert pos_alias.data_ptr() - base == pos.data_ptr() - storage_ptr
    assert vel_alias.data_ptr() - base == vel.data_ptr() - storage_ptr
    loaded.tensors["positions"].push()
    loaded.replay()
    loaded.tensors["velocities"].pull()
    torch.cuda.synchronize()
    _assert_state(pos, vel, pos.cpu().numpy() + 1.0)
    pointers = (base, pos_alias.data_ptr(), vel_alias.data_ptr())
    with monkeypatch.context() as patch:
        _forbid_sync(patch, loaded.graph)
        with torch.cuda.stream(loaded.torch_stream):
            for _ in range(5):
                pos.add_(0.25)
                loaded.tensors["positions"].push()
                loaded.replay()
                loaded.tensors["velocities"].pull()
            vel.zero_()
            loaded.replay()
            loaded.tensors["velocities"].pull()
    torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    _assert_state(pos, vel, pos.cpu().numpy() + 1.0)
    assert pointers == (
        loaded.graph.get_param_ptr("positions"),
        pos_alias.data_ptr(),
        vel_alias.data_ptr(),
    )
    loaded.close()
    live.close()


def test_fp64_default_rejects_f32_without_copy():
    tensor = torch.zeros(4, dtype=torch.float32, device="cuda:0")
    with pytest.raises(RuntimeError, match="Cannot convert Torch type"):
        wrap(tensor)


def test_version_guard_rejects_warp_120(monkeypatch):
    tensor = torch.zeros(4, dtype=torch.float64, device="cuda:0")
    monkeypatch.setattr(wp, "__version__", "1.20.0")
    with pytest.raises(RuntimeError, match="Warp 1.17.0 required"):
        wrap(tensor)
    with pytest.raises(RuntimeError, match="Warp 1.17.0 required"):
        LiveGraph(lambda: None)
    with pytest.raises(RuntimeError, match="Warp 1.17.0 required"):
        LoadedGraph("missing", {}, {})

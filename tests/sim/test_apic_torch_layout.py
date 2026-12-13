"""Regressions for explicit APIC layouts and standalone Warp wrapping."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from dataclasses import replace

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
]
N = 16


@wp.kernel
def copy_strided(
    src: wp.array2d[wp.float64], dst: wp.array2d[wp.float64]
):
    i, j = wp.tid()
    dst[i, j] = src[i, j]


@wp.kernel
def copy_vec(
    src: wp.array2d[wp.vec3d], dst: wp.array2d[wp.vec3d]
):
    i, j = wp.tid()
    dst[i, j] = src[i, j]


@pytest.fixture(scope="module", autouse=True)
def runtime():
    wp.init()
    wp.load_module(device="cuda:0")


def _state():
    storage = torch.arange(
        (N + 2) * 12, dtype=torch.float64, device="cuda:0"
    ).reshape(N + 2, 12)
    return storage, storage[1:-1, 0:6:2], storage[1:-1, 6:12:2]


def _layout(wrapped):
    return TensorLayout(
        dtype=wrapped.dtype,
        shape=tuple(wrapped.shape),
        strides=tuple(wrapped.strides),
        storage_offset_bytes=wrapped.ptr - wrapped._storage_base_ptr,
        storage_nbytes=wrapped._storage_nbytes,
    )


def _save_scalar(tmp_path, pos, vel):
    pos_w, vel_w = wrap(pos), wrap(vel)

    def body():
        wp.launch(
            copy_strided, dim=(N, 3), inputs=[pos_w, vel_w], device="cuda:0"
        )

    live = LiveGraph(body)
    path = str(tmp_path / "scalar")
    wp.capture_save(
        live.graph,
        path,
        inputs={"positions": pos_w, "velocities": vel_w},
        outputs={"positions": pos_w, "velocities": vel_w},
    )
    return path, live, {
        "positions": _layout(pos_w),
        "velocities": _layout(vel_w),
    }


@pytest.fixture(scope="module")
def scalar_capture(tmp_path_factory):
    storage, pos, vel = _state()
    path, live, layouts = _save_scalar(
        tmp_path_factory.mktemp("scalar"), pos, vel
    )
    yield path, storage, pos, vel, layouts
    live.close()


def _wrong_template(kind, storage, pos):
    makers = {
        "offset": lambda: storage[2:, 0:6:2],
        "shape": lambda: storage[1:-1, 0:6].reshape(N, 2, 3),
        "strides": lambda: pos.as_strided((N, 3), (12, 3)),
    }
    return makers[kind]()


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("offset", "storage_offset_bytes"),
        ("shape", "shape"),
        ("strides", "strides"),
    ],
)
def test_loaded_rejects_same_storage_wrong_layout(
    scalar_capture, kind, field
):
    path, storage, pos, vel, layouts = scalar_capture
    templates = {
        "positions": _wrong_template(kind, storage, pos),
        "velocities": vel,
    }
    with pytest.raises(ValueError, match=field):
        LoadedGraph(path, templates, layouts)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.uint64])
def test_loaded_rejects_same_storage_wrong_dtype(scalar_capture, dtype):
    path, storage, pos, vel, layouts = scalar_capture
    reinterpreted = storage.view(dtype)
    templates = {
        "positions": reinterpreted[1:-1, 0:6:2],
        "velocities": vel,
    }
    with pytest.raises(RuntimeError, match="Cannot convert Torch type"):
        LoadedGraph(path, templates, layouts)


def test_loaded_rejects_wrong_allocation_nbytes(scalar_capture):
    path, _, pos, vel, layouts = scalar_capture
    layouts = dict(layouts)
    layouts["positions"] = replace(
        layouts["positions"],
        storage_nbytes=layouts["positions"].storage_nbytes - 8,
    )
    with pytest.raises(ValueError, match="storage_nbytes"):
        LoadedGraph(path, {"positions": pos, "velocities": vel}, layouts)


def test_loaded_requires_exact_layout_names(scalar_capture):
    path, _, pos, vel, layouts = scalar_capture
    templates = {"positions": pos, "velocities": vel}
    with pytest.raises(TypeError):
        LoadedGraph(path, templates)
    with pytest.raises(ValueError, match="Layouts.*missing"):
        LoadedGraph(path, templates, {"positions": layouts["positions"]})
    extra = dict(layouts, unused=layouts["positions"])
    with pytest.raises(ValueError, match="Layouts.*extra"):
        LoadedGraph(path, templates, extra)


def test_loaded_vector_layout_and_wrong_offset(tmp_path):
    storage, pos, vel = _state()
    pos = storage[1:-1, 0:6].reshape(N, 2, 3)
    vel = storage[1:-1, 6:12].reshape(N, 2, 3)
    pos_w = wrap(pos, dtype=wp.vec3d)
    vel_w = wrap(vel, dtype=wp.vec3d)

    def body():
        wp.launch(copy_vec, dim=(N, 2), inputs=[pos_w, vel_w],
                  device="cuda:0")

    live = LiveGraph(body)
    path = str(tmp_path / "vectors")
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
    loaded = LoadedGraph(path, {"positions": pos, "velocities": vel}, layouts)
    assert loaded.tensors["positions"].alias.stride() == (12, 3, 1)
    loaded.tensors["positions"].push()
    loaded.replay()
    loaded.tensors["velocities"].pull()
    torch.cuda.synchronize()
    torch.testing.assert_close(vel, pos)
    loaded.close()

    wrong_pos = storage[2:, 0:6].reshape(N, 2, 3)
    with pytest.raises(ValueError, match="storage_offset_bytes"):
        LoadedGraph(
            path, {"positions": wrong_pos, "velocities": vel}, layouts
        )
    live.close()


@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64])
def test_loaded_vector_rejects_wrong_scalar_dtype(tmp_path, dtype):
    storage, pos, vel = _state()
    pos = storage[1:-1, 0:6].reshape(N, 2, 3)
    vel = storage[1:-1, 6:12].reshape(N, 2, 3)
    pos_w = wrap(pos, dtype=wp.vec3d)
    vel_w = wrap(vel, dtype=wp.vec3d)

    def body():
        wp.launch(copy_vec, dim=(N, 2), inputs=[pos_w, vel_w],
                  device="cuda:0")

    live = LiveGraph(body)
    path = str(tmp_path / "vector_dtype")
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
    wrong = storage.view(dtype)
    templates = {
        "positions": wrong[1:-1, 0:6].reshape(N, 2, 3),
        "velocities": vel,
    }
    with pytest.raises(RuntimeError, match="Cannot convert Torch type"):
        LoadedGraph(path, templates, layouts)
    live.close()


def test_wrap_initializes_warp_in_fresh_process():
    script = textwrap.dedent(
        """
        import torch
        from sensetwin.sim.backends.apic_torch import wrap

        tensor = torch.arange(4, dtype=torch.float64, device="cuda:0")
        wrapped = wrap(tensor)
        assert wrapped.ptr == tensor.data_ptr()
        assert wrapped.shape == (4,)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

"""The frames a camera sensor produces, and the tier's own readers of them.

The camera reads its colour out of a renderer buffer whose channel layout is upstream's declaration, hands depth
through as metres or as nothing at all, and masks the pixels a lens has no ray for. What is pinned here is that none
of those choices reaches the numbers a run reads.
"""

from __future__ import annotations

import numpy as np
import pytest

from hardware.sensors import rays

from _camera_scene import WRIST_CAMERA


def test_the_frame_is_read_from_whichever_layout_the_renderer_wrote() -> None:
    """A frame's channel axis is upstream's business; the numbers must not depend on which one it is.

    The camera stores RGB as a three-channel *view* of the RGBA buffer it renders into, and where that view's axes sit
    is the renderer's declaration rather than this tier's. What this tier owns is that everything downstream sees one
    shape — and that reading the frame is what makes a due camera render, which is the property
    :func:`hardware.sensors.camera.frame_buffer` documents and :mod:`tasks.mdp.cameras` depends on.
    """
    from hardware.sensors.camera import frame_buffer, frame_rgb, to_nhwc

    class _Tensor:
        """A stand-in for a torch tensor: what the layout rule and the reader touch."""

        def __init__(self, array):
            self.array = array

        @property
        def shape(self):
            return self.array.shape

        def permute(self, *axes):
            return _Tensor(np.transpose(self.array, axes))

        def __getitem__(self, item):
            return _Tensor(self.array[item])

    nhwc = _Tensor(np.zeros((2, 3, 4, 3), dtype=np.uint8))
    nchw = _Tensor(np.zeros((2, 3, 4, 5), dtype=np.uint8))
    assert to_nhwc(nhwc) is nhwc, "already channels-last: a view and not a copy"
    assert to_nhwc(nchw).shape == (2, 4, 5, 3)
    rgba = _Tensor(np.zeros((1, 270, 480, 4), dtype=np.uint8))
    assert to_nhwc(rgba).shape == (1, 270, 480, 4), "an alpha channel is not permuted and not dropped"

    class _Buffer:
        def __init__(self, array):
            self.torch = _Tensor(array)

    class _Sensor:
        def __init__(self, output):
            self.data = type("Data", (), {"output": output})()

    sensor = _Sensor({"rgb": _Buffer(np.full((1, 2, 3, 4), 9, dtype=np.uint8))})
    assert frame_buffer(sensor).torch.shape == (1, 2, 3, 4), "the buffer itself, not a view of one channel"
    assert frame_rgb(sensor).shape == (1, 2, 3, 3), "and the frame is its three colour channels"

    class _NoColour:
        def __init__(self):
            self.data = type("Data", (), {"output": {"depth": object()}})()
            self.cfg = type("Cfg", (), {"prim_path": "/World/Camera"})()

    with pytest.raises(RuntimeError, match="no 'rgb' output"):
        frame_rgb(_NoColour())


def test_the_host_reader_returns_colour_and_depth_when_it_was_asked_for() -> None:
    """The sensor's host reader: colour as ``(n, h, w, 3)`` uint8, and depth as metres or nothing at all.

    It is the sensor's own function rather than a caller's, because both halves are statements about what a camera
    produces: a frame has three colour channels whatever the buffer's layout is, and depth is a ray-hit distance in
    metres that a sensor which was never asked for it simply does not have.
    """
    from hardware.sensors.camera import frames_from_sensor

    class _Tensor:
        """A stand-in for a torch tensor: what the reader moves to the host, and nothing else."""

        def __init__(self, array):
            self.array = array

        @property
        def shape(self):
            return self.array.shape

        def permute(self, *axes):
            return _Tensor(np.transpose(self.array, axes))

        def __getitem__(self, item):
            return _Tensor(self.array[item])

        def dim(self):
            return int(self.array.ndim)

        def to(self, _device):
            return self

        def numpy(self):
            return self.array

        def astype(self, dtype):
            return self.array.astype(dtype)

    class _Buffer:
        def __init__(self, array):
            self.torch = _Tensor(array)

    class _Sensor:
        def __init__(self, output):
            self.data = type("Data", (), {"output": output})()

    both = _Sensor(
        {
            "rgb": _Buffer(np.full((1, 2, 3, 4), 7, dtype=np.uint8)),
            "depth": _Buffer(np.full((1, 2, 3, 1), 0.5, dtype=np.float32)),
        }
    )
    rgb, depth = frames_from_sensor(both)
    assert rgb.shape == (1, 2, 3, 3) and rgb.dtype == np.uint8
    assert depth is not None and depth.shape == (1, 2, 3) and depth.dtype == np.float32

    colour_only = _Sensor({"rgb": _Buffer(np.full((1, 2, 3, 4), 7, dtype=np.uint8))})
    _, no_depth = frames_from_sensor(colour_only)
    assert no_depth is None, "a camera never asked for depth has none, and that is not an error to read"


def test_a_pixel_the_lens_has_no_ray_for_is_black_in_colour_and_in_depth() -> None:
    """The mask, measured on the frame a run reads: a fisheye whose image circle is smaller than its sensor.

    A 180-degree orthographic fisheye at this tier's resolution has a disc exactly the width of the frame, so its image
    circle stops 240.0 px from the optical centre and **7204 of 129600 pixels** are outside it — **5.56 %** of the
    frame, the four corners. ``LensModel.unproject`` answers those pixels with the domain's edge, so the tracer drew one
    ray repeated across a region that is not that ray's picture; the reader masks them instead. Colour on the **device**,
    because the MDP's own kernel reads that buffer where the renderer wrote it; depth here, because the plane only ever
    arrives through this reader. A lens that covers its frame allocates no mask and nothing is written at all.
    """
    import warp as wp

    from hardware.sensors.camera import (
        LENS_ATTRIBUTE,
        InstalledLens,
        _blank_no_ray_plane,
        frame_buffer,
        installed_lens,
    )
    from hardware.sensors.lens import LensModel

    height, width = 270, 480
    lens = LensModel.from_fov("fisheye_orthographic", 180.0, width=width, height=height)
    grid = rays.ray_grid(lens)
    assert (grid.outside, grid.pixels) == (7204, 129600)

    class _Buffer:
        """A renderer buffer: the warp array the kernel writes, which is what a reader masks."""

        def __init__(self, array, dtype):
            self.warp = wp.array(array, dtype=dtype, device="cpu")

    class _Sensor:
        def __init__(self, output):
            self.data = type("Data", (), {"output": output})()

    def _sensor(lens_grid, *, blank):
        sensor = _Sensor(
            {
                "rgb": _Buffer(np.full((1, height, width, 4), 7, dtype=np.uint8), wp.uint8),
                "depth": _Buffer(np.full((1, height, width, 1), 0.5, dtype=np.float32), wp.float32),
            }
        )
        setattr(sensor, LENS_ATTRIBUTE, InstalledLens(grid=lens_grid, blank=blank))
        return sensor

    masked = _sensor(grid, blank=wp.array(~grid.inside, dtype=wp.bool, device="cpu"))
    hidden = ~grid.inside
    colour = frame_buffer(masked).warp.numpy()
    assert int(colour[:, hidden].max()) == 0, "a pixel the lens has no ray for comes back black"
    assert int(colour[:, grid.inside].min()) == 7, "and a pixel it has a ray for is untouched"

    depth = np.full((1, height, width), 0.5, dtype=np.float32)
    masked_plane = _blank_no_ray_plane(depth, installed_lens(masked))
    assert float(masked_plane[:, hidden].max()) == 0.0, "depth is 0.0 m there, the renderer's own miss sentinel"
    assert float(masked_plane[:, grid.inside].min()) == 0.5

    covered = frame_buffer(_sensor(rays.ray_grid(WRIST_CAMERA.lens), blank=None)).warp.numpy()
    assert int(covered.min()) == 7, "a lens that covers its frame has no mask, so nothing is written"

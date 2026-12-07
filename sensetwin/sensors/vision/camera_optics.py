"""The optics a live sensor holds, and how a frame is read out through them.

The grid a tracer is handed, the mask of the pixels a lens has no ray for, and the resample plan a
prim-reading backend needs, all travelling on the sensor under one attribute. This is also the readers'
shared half: where a rendered frame lives, what the lens does to it, and the frame the renderer wrote.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import warp as wp

from sensetwin.sensors.vision.camera_config import CAMERA_DATA_TYPES
from sensetwin.sensors.vision.camera_level import level_camera
from sensetwin.sensors.vision.lens import LensModel
from sensetwin.sensors.vision.rays import RayGrid


LENS_ATTRIBUTE: str = "_osl_installed_lens"
"""The attribute :func:`install_lens` and :func:`install_resample` leave a mount's optics on its sensor under [-].

A sensor is where a frame is read from and a lens is what that frame is drawn through, and the live sensor object is
the only thing both a renderer and a reader hold: the renderer has the ray grid (``RenderData.camera_rays``), the reader
has the buffers. So the grid, the mask it implies and the resample plan a prim-reading backend needs all travel on the
sensor, and :func:`installed_lens` is the one place that reads them back. A camera nobody installed a lens on has no
such attribute — its frames come from the prim's own pinhole, which covers every pixel — so nothing is masked and nothing
is resampled.
"""


class _DeviceMap:
    """A resample plan's arrays as the *renderer's device* holds them, built on the first frame read [-].

    Lazily, because the host-side map needs nothing but numpy while the device arrays need a device and a frame shape
    that only exist once the sensor has buffers — which is what lets :func:`install_resample` be called where the scene
    is built and still leave no GPU work behind for a camera nobody reads. One instance per plan, so the upload happens
    once per camera rather than once per frame.
    """

    def __init__(self) -> None:
        self.shape: tuple[int, ...] | None = None
        """The frame shape the arrays were built for [-], or ``None`` before the first read.

        Carried because the *number of environments* is not known where the plan is made, and a sensor whose tiling
        changes has to be re-uploaded rather than read through a stale map.
        """

        self.columns: Any = None
        self.rows: Any = None
        self.seen: Any = None
        self.scratch: Any = None
        """``(n, height, width, 3)`` uint8 the gather lands in [-] — the frame that is **delivered**.

        A buffer of this tier's own rather than the renderer's, and that is load-bearing rather than tidy: the map is a
        gather, so writing the result back over the frame it was gathered from would make a second read of one rendered
        frame resample it *twice*. Gathering into a scratch leaves the renderer's own frame untouched, so reading a
        frame twice delivers the same picture twice.
        """

        self.delivered: Any = None
        """The scratch as a buffer of the same kind the renderer hands out [-]; see :func:`_resample_lens`."""


@dataclass(frozen=True, slots=True)
class ResamplePlan:
    """A frame drawn through one lens and delivered through another: the map, and where the gather lands.

    What a prim-reading backend needs and a ray tracer does not. ``source`` is the lens the renderer was actually given
    — the covering pinhole the camera prim carries — and ``target`` is the lens the mount states, which is what every
    reader of the frame is handed. The two are one camera, so the map is between two lenses at one resolution and the
    frame's shape is the target's.

    Attributes:
        source: The lens the renderer draws, i.e. the covering pinhole (:func:`~sensetwin.sensors.lens.covering_pinhole`).
        target: The lens the mount states, which the delivered frame is in.
        columns: ``(height, width)`` float32 fractional column indices into the source frame, on the **host**; see
            :func:`~sensetwin.sensors.lens.pixel_map` for the convention.
        rows: The same for rows.
        seen: ``(height, width)`` bool on the host, ``True`` where the source lens had a pixel for the target's ray. The
            pixels it is ``False`` for are delivered black, which is the same frame the tracer draws when a lens has no
            ray for a pixel (:func:`sensetwin.sensors.rays.limitation`).
        device: The uploaded arrays, the gather's scratch and the delivered buffer; see :class:`_DeviceMap`.
    """

    source: LensModel
    target: LensModel
    columns: Any
    rows: Any
    seen: Any
    device: _DeviceMap = field(default_factory=_DeviceMap)


@dataclass(frozen=True, slots=True)
class InstalledLens:
    """A mount's optics as a live sensor holds them: the grid, the mask it implies, and the resample a prim needs.

    Exactly one of the two routes is set, and which one is the backend's own
    (:data:`sensetwin.sensors.renderers.RendererSpec.lens`): a tracer is given a ray **grid**
    (:func:`install_lens`), and a prim-reading backend is given a **resample** plan (:func:`install_resample`).

    Attributes:
        grid: The mount's rays, one origin and one direction per pixel
            (:func:`sensetwin.sensors.rays.ray_grid`), or ``None`` for a lens that reaches the renderer as a resample
            plan instead — where the rays are not this tier's business, because the renderer draws a covering pinhole
            and the map is what says which of its pixels each delivered pixel came from.
        blank: ``(height, width)`` bool **on the renderer's device**, ``True`` where the lens has no ray and the frame
            is black, or ``None`` for a lens whose frame lies entirely inside its own projection. That ``None`` is the
            ordinary case and the reason the mask costs nothing when there is nothing to mask: no array, no kernel.
        resample: The map from the lens the renderer draws into the lens the mount states, or ``None`` for a frame that
            is already the mount's. See :class:`ResamplePlan`.
    """

    grid: RayGrid | None
    blank: Any | None = None
    resample: ResamplePlan | None = None


def installed_lens(sensor: Any) -> InstalledLens | None:
    """Returns the optics :func:`install_lens` gave this sensor, or ``None`` for a camera nobody installed a lens on.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``.

    Returns:
        What the sensor is drawn through, or ``None``.
    """
    return getattr(sensor, LENS_ATTRIBUTE, None)


@wp.kernel
def _blank_kernel(rgb: wp.array(dtype=wp.uint8, ndim=4), blank: wp.array(dtype=wp.bool, ndim=2)):
    """Zeroes the colour of every pixel a lens has no ray for, in place.

    One thread per (environment, row, column, channel) of the frame, over the buffer the renderer wrote: the same
    indexing the MDP's own frame kernel uses, so a strided view of the RGBA buffer is masked as the frame it is a view
    of.
    """
    env, row, column, channel = wp.tid()
    if blank[row, column]:
        rgb[env, row, column, channel] = wp.uint8(0)


def _blank_no_ray(buffer: Any, lens: InstalledLens | None) -> Any:
    """Masks the pixels a lens has no ray for in a rendered buffer, and returns the buffer.

    The frame a camera produced is the frame *with this region black*: the ray tracer was handed the domain's edge for
    those pixels (:mod:`sensetwin.sensors.rays`), so what it drew there is one ray repeated over a region that is not
    that ray's picture. Zeroing it here rather than at a copy is what makes the MDP's kernel — which reads the device
    buffer straight — see the same frame as a video does. Idempotent, and skipped entirely for every lens whose frame
    lies inside its own projection, which is every lens the tier ships.

    Args:
        buffer: The renderer's colour buffer, as :func:`frame_buffer` returns it (``.warp`` is the array to mask).
        lens: What the sensor is drawn through, or ``None``.

    Returns:
        The same buffer.
    """
    if lens is None or lens.blank is None:
        return buffer
    array = getattr(buffer, "warp", None)
    if array is None:
        return buffer
    wp.launch(_blank_kernel, dim=tuple(array.shape), inputs=[array, lens.blank], device=array.device)
    return buffer


@wp.kernel
def _gather_kernel(
    src: wp.array(dtype=wp.uint8, ndim=4),
    columns: wp.array(dtype=wp.float32, ndim=2),
    rows: wp.array(dtype=wp.float32, ndim=2),
    seen: wp.array(dtype=wp.bool, ndim=2),
    dst: wp.array(dtype=wp.uint8, ndim=4),
):
    """Samples ``src`` through a lens map into ``dst``, bilinearly, one thread per (environment, row, column, channel).

    The map's own convention: ``columns``/``rows`` are fractional indices into ``src``'s pixel grid, where a pixel's
    value sits at its integer index, and the clamp at the border is the host sampler's own
    (:func:`visualization.reproject._bilinear`) — the caller has established that every sample is inside the frame, and
    the two neighbours an interpolation needs can fall one pixel outside it at the very edge, which is a ray the border
    pixel did see. A pixel with no sample is written **zero**, which is the same black the tracer's frames carry where a
    lens has no ray for a pixel.

    ``dst`` is a separate array from ``src`` and has to be: the map is a gather, so a pixel would otherwise be read after
    something had already been written over the value it needed. It is also the frame that is *delivered*, which is what
    makes reading one rendered frame twice deliver the same picture twice — the frame the renderer wrote is never
    touched.
    """
    env, row, column, channel = wp.tid()
    if not seen[row, column]:
        dst[env, row, column, channel] = wp.uint8(0)
        return
    width = src.shape[2]
    height = src.shape[1]
    x = wp.clamp(columns[row, column], 0.0, float(width) - 1.0)
    y = wp.clamp(rows[row, column], 0.0, float(height) - 1.0)
    left = int(wp.floor(x))
    top = int(wp.floor(y))
    right = wp.min(left + 1, width - 1)
    bottom = wp.min(top + 1, height - 1)
    fx = x - float(left)
    fy = y - float(top)
    value = (
        float(src[env, top, left, channel]) * (1.0 - fx) * (1.0 - fy)
        + float(src[env, top, right, channel]) * fx * (1.0 - fy)
        + float(src[env, bottom, left, channel]) * (1.0 - fx) * fy
        + float(src[env, bottom, right, channel]) * fx * fy
    )
    dst[env, row, column, channel] = wp.uint8(wp.clamp(wp.round(value), 0.0, 255.0))


def _upload(plan: ResamplePlan, buffer: Any) -> _DeviceMap:
    """Returns the plan's map as the frame's device and shape hold it, uploading it the first time.

    Args:
        plan: The plan, whose host-side map is always there.
        buffer: The colour buffer the renderer hands out, which is what says the device, the tiling and the kind of
            buffer this tier has to hand back.

    Returns:
        The uploaded map, with its scratch buffer and the delivered buffer around it, reused from then on.
    """
    device = plan.device
    array = buffer.warp
    if device.shape == tuple(array.shape):
        return device
    device.columns = wp.array(
        np.ascontiguousarray(plan.columns.reshape(plan.target.height, plan.target.width), dtype=np.float32),
        dtype=wp.float32,
        device=array.device,
    )
    device.rows = wp.array(
        np.ascontiguousarray(plan.rows.reshape(plan.target.height, plan.target.width), dtype=np.float32),
        dtype=wp.float32,
        device=array.device,
    )
    device.seen = wp.array(
        np.ascontiguousarray(plan.seen.reshape(plan.target.height, plan.target.width)), dtype=wp.bool, device=array.device
    )
    device.scratch = wp.zeros(tuple(array.shape), dtype=wp.uint8, device=array.device)
    # The same kind of buffer the renderer handed us, around our own array: the reader above this line only ever wants
    # `.warp` and `.torch`, and building one from the class we were given is what keeps `hardware` from importing the
    # stack's own proxy type — which is the seam's business and not this module's.
    device.delivered = type(buffer)(device.scratch)
    device.shape = tuple(array.shape)
    return device


def _resample_lens(buffer: Any, lens: InstalledLens | None) -> Any:
    """Returns the frame the mount's lens sees, from a frame a covering pinhole was drawn through.

    The second of the two things a lens does to a frame where the frame lives (the first is :func:`_blank_no_ray`), and
    it is here rather than at a copy for the same reason: the MDP's own kernel reads the device buffer straight, where a
    video reads it through :func:`frames_from_sensor`, and one frame has to be the same picture at both ends. Skipped
    entirely for a camera no plan was installed on, which is every tracer camera and every prim-reading camera whose
    lens the prim states exactly — those are handed their own buffer back.

    **The renderer's buffer is read and never written.** The gather lands in a scratch array of this tier's own, so the
    frame the renderer drew stays the covering pinhole's and every read delivers the same resample of it; writing the
    result back would mean a frame read twice was resampled twice, which is not the identity of anything.

    Args:
        buffer: The renderer's colour buffer, as :func:`frame_buffer` returns it (``.warp`` is the array to resample).
        lens: What the sensor is drawn through, or ``None``.

    Returns:
        The delivered buffer — the renderer's own where nothing is resampled, and the scratch otherwise.
    """
    if lens is None or lens.resample is None:
        return buffer
    array = getattr(buffer, "warp", None)
    if array is None:
        return buffer
    device = _upload(lens.resample, buffer)
    wp.launch(
        _gather_kernel,
        dim=tuple(array.shape),
        inputs=[array, device.columns, device.rows, device.seen, device.scratch],
        device=array.device,
    )
    return device.delivered


def _drawn_frame(sensor: Any) -> tuple[Any, InstalledLens | None]:
    """Returns the frame the renderer drew and what the sensor is drawn through, levelling the camera first.

    The shared half of :func:`frame_buffer` and :func:`prim_frame`, and the one place that knows where a rendered frame
    lives and what the sensor's own lens does to it before any plan of this tier's is applied. The camera is levelled
    here because the pose is taken by a read, so it has to be on the prim before anything touches ``sensor.data``.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``.

    Returns:
        ``(buffer, lens)``: the colour output buffer as the renderer wrote it, with the mask this tier applies at the
        renderer's own lens, and what the sensor is drawn through.

    Raises:
        RuntimeError: If the sensor has no data yet, or no ``"rgb"`` output — the second being a camera whose
            ``data_types`` does not ask for colour, which renders nothing this framework can put in a picture.
    """
    level_camera(sensor)
    data = getattr(sensor, "data", None)
    if data is None:
        prim = getattr(getattr(sensor, "cfg", None), "prim_path", None) or type(sensor).__name__
        raise RuntimeError(
            f"camera {prim} has no buffers yet, so there is no frame to read; a frame belongs to a sensor the scene has "
            f"initialized"
        )
    output = getattr(data, "output", None) or {}
    buffer = output.get("rgb")
    if buffer is None:
        prim = getattr(getattr(sensor, "cfg", None), "prim_path", None) or type(sensor).__name__
        raise RuntimeError(
            f"camera {prim} has no 'rgb' output; its data types are {sorted(output)}. Colour is what a frame is: ask "
            f"for {list(CAMERA_DATA_TYPES)} in the camera config (`sensetwin.sensors.camera.camera_cfg` does)"
        )
    lens = installed_lens(sensor)
    return _blank_no_ray(buffer, lens), lens


def prim_frame(sensor: Any) -> Any:
    """Returns the frame the renderer drew, through the lens the camera prim states, with nothing this tier adds.

    :func:`frame_buffer` is the frame a **reader** is handed; this is the frame the **renderer wrote**, and the two are
    the same buffer until a resample plan is installed (:func:`install_resample`). A plan exists because a prim-reading
    backend draws the *covering pinhole* where the mount states a lens the prim cannot carry (``docs/sensors_and_calibration.md``),
    and the gather that turns one into the other reads this buffer and never writes it — the delivered frame is a scratch
    of this tier's own (:func:`_resample_lens`). So this is the frame a plan's map is *about*: the plan's source lens is
    the prim's, and these are the pixels it samples.

    **A measurement of the map needs this, and not a second render.** The claim a plan makes is that the lens the render
    path applies *is* the one a re-projection of a recording uses, and both sides of that comparison have to be the same
    render's pixels: a source frame taken from a second build puts the backend's own run-to-run movement inside the
    measurement. That movement is small and **not** zero — one scene's sensors block built repeatedly in a single process
    comes back with some frames differing by a few counts of 255 on a few hundred pixels, and the movement grows with the
    load the rest of the suite puts on the device — where the two routes to the lens agree on **0** pixels beyond 8 of
    255 (``tests/integration/test_renderer_backends.py``).

    Every camera but a re-lensed one is unaffected by the gather, so this is :func:`frame_buffer` for all of them.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``.

    Returns:
        The colour output buffer the renderer wrote, before this tier's lens is applied to it.

    Raises:
        RuntimeError: If the sensor has no data yet, or no ``"rgb"`` output; see :func:`frame_buffer`.
    """
    return _drawn_frame(sensor)[0]


def _blank_no_ray_plane(depth: np.ndarray, lens: InstalledLens | None) -> np.ndarray:
    """Zeroes the depth of every pixel a lens has no ray for, in place, and returns the plane.

    Args:
        depth: ``(n, h, w)`` depth in metres [m].
        lens: What the sensor is drawn through, or ``None``.

    Returns:
        The same plane.
    """
    if lens is not None and lens.grid is not None and lens.grid.outside:
        depth[:, ~lens.grid.inside] = 0.0
    return depth

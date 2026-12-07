"""Re-projecting a rendered frame: the same instant seen through another lens.

**Why this exists.** A recording is a fixed set of pixels, each with one ray. Whatever the run's lens was, the frame
holds that lens' samples and nothing else: a fisheye or a panorama cannot be *rendered* from it, only **derived**. A
recording states the lens its frames were drawn through (:attr:`~recording.schema.CameraSpec.lens`), so every pixel of
an already-rendered frame has a known ray, and a ray can be projected into any other lens of the same camera. That is
what this module does — one picture in, another picture out, no simulator, no GPU, no second render.

It is also how a *wider* view is made from a recording that was drawn through a narrow lens, and that is the one thing
it cannot do well: a run whose mount names a fisheye draws one directly, with a ray for every pixel
(:mod:`sensetwin.sensors.rays`), where this path has no sample outside the recorded lens' own field of view.

**The same mapping is what a renderer that can only be given a pinhole does with a lens it cannot be told about.**
``ovrtx`` draws a covering pinhole and the frame is resampled into the mount's lens *in the buffer it lives in*
(``sensetwin.sensors.camera.install_resample``, ``docs/sensors_and_calibration.md``), so the MDP, a recording and a video all read
the lens the mount states. That path is a device-side gather of the very same map —
:func:`~sensetwin.sensors.lens.pixel_map` is the one implementation of it, and this module is the frame-level wrapper
around it.

**What it can and cannot do.** It moves a picture between two *angular* projections, and it is honest about the two cases
where it cannot:

* An **orthographic** lens is refused on either side. Its rays are parallel, so a pixel does not name a ray direction
  and a direction does not name a distance: reprojecting *from* one loses the depth that placing a ray needs, and
  reprojecting *to* one needs the lateral extent at a depth that a 2-D frame does not carry. The state rasteriser draws
  those frames where the geometry is still three-dimensional (:mod:`visualization.software`).
* A ray the **source** lens has no pixel for — outside its field of view, behind a pinhole, or past the angle it was
  characterised to — has no colour in the frame. Those pixels are left at the background rather than filled from the
  nearest edge pixel, so a target view wider than its source is visibly empty at the edge instead of plausible and
  wrong. Nothing is stretched to cover it.

**The interpolation is bilinear, and the sampling is per target pixel.** For each pixel of the target frame its ray is
computed and projected into the source lens, which is the direction that leaves no hole and costs one ray per *output*
pixel. Nearest-neighbour would be cheaper and would alias a fisheye's rim into visible blocks.
"""

from __future__ import annotations

import numpy as np

from sensetwin.sensors.vision.lens import ANGULAR_MODES, MODE_ORTHOGRAPHIC, LensModel, pixel_map

__all__ = ["ReprojectionError", "reproject"]


class ReprojectionError(ValueError):
    """Raised when a pair of lenses cannot be reprojected between, naming which one and why."""


def reproject(
    frame: np.ndarray,
    source: LensModel,
    target: LensModel,
    *,
    background: int | tuple[int, ...] | None = None,
) -> np.ndarray:
    """Returns a frame of the same instant, seen through ``target`` instead of ``source``.

    Args:
        frame: ``(H, W)`` or ``(H, W, C)`` samples recorded through ``source``; a colour frame is uint8, a depth plane
            is float32 and goes through the same resampling.
        source: The lens the frame was recorded through — its projection, its focal length and its principal point.
        target: The lens to view it through. Its resolution is the output's, and it need not match the source's.
        background: Fill for pixels the source lens cannot see: a scalar, or one per channel, or ``None`` for zero.

    Returns:
        The target lens' frame, ``(target.height, target.width, ...)``, of the frame's own dtype.

    Raises:
        ReprojectionError: If either lens is orthographic, or the frame's shape does not match the source lens.
    """
    for role, lens in (("source", source), ("target", target)):
        if lens.mode == MODE_ORTHOGRAPHIC:
            raise ReprojectionError(
                f"the {role} lens is an orthographic projection and a 2-D frame cannot be reprojected through it: its "
                f"rays are parallel, so a pixel does not name a ray direction and a direction does not name a distance. "
                f"Draw an orthographic frame where the geometry still has three dimensions (visualization.software), or "
                f"reproject between two of {', '.join(ANGULAR_MODES)}"
            )

    pixels = np.asarray(frame)
    if pixels.ndim not in (2, 3) or pixels.shape[:2] != (source.height, source.width):
        raise ReprojectionError(
            f"a {source.height}x{source.width} source lens was given a frame of shape {pixels.shape}; the source lens "
            f"describes the frame it came from, so a mismatch here would reproject a picture through the wrong optics"
        )

    # One ray per *target* pixel, in the optical frame of the camera the two lenses belong to — which is why only their
    # optics may differ. The map is the lens module's own (:func:`~sensetwin.sensors.lens.pixel_map`), so a resample on a
    # render path and a re-projection of a recording cannot disagree about where a pixel came from; the orthographic
    # check above is this module's, and it is here so the refusal carries a viewer's error type rather than a ValueError.
    columns, rows, seen = pixel_map(source, target)

    if pixels.ndim == 2:
        out = np.full(target.height * target.width, 0.0 if background is None else float(background))
        out[seen] = _bilinear(pixels.astype(float), columns[seen], rows[seen])
        return out.reshape(target.height, target.width).astype(pixels.dtype)

    channels = pixels.shape[2]
    fills = _fill(background, channels)
    out = np.empty((target.height * target.width, channels), dtype=float)
    out[:] = fills
    for channel in range(channels):
        out[seen, channel] = _bilinear(pixels[:, :, channel].astype(float), columns[seen], rows[seen])
    return out.reshape(target.height, target.width, channels).astype(pixels.dtype)


def _fill(background: int | tuple[int, ...] | None, channels: int) -> np.ndarray:
    """Returns one fill value per channel.

    Args:
        background: The caller's fill, or ``None`` for zero.
        channels: How many channels to fill [-].

    Returns:
        The ``(channels,)`` fill.

    Raises:
        ReprojectionError: If the fill has a length that is neither one nor the channel count.
    """
    if background is None:
        return np.zeros(channels)
    if isinstance(background, (int, float, np.integer, np.floating)):
        return np.full(channels, float(background))
    values = tuple(float(value) for value in background)
    if len(values) == 1:
        return np.full(channels, values[0])
    if len(values) != channels:
        raise ReprojectionError(f"a {channels}-channel frame was given a {len(values)}-value background {background!r}")
    return np.array(values)


def _bilinear(plane: np.ndarray, columns: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Samples a plane bilinearly at fractional pixel coordinates, clamping at the border.

    Clamping rather than refusing: the caller has already established that each sample is inside the frame, and the two
    neighbouring samples the interpolation needs can fall one pixel outside it at the very edge. A ray at the edge pixel
    of a source frame is a ray the source did see, and refusing it would carve a one-pixel hole around every frame.

    Args:
        plane: ``(H, W)`` float samples.
        columns: ``(n,)`` fractional column coordinates, each inside the plane.
        rows: ``(n,)`` fractional row coordinates, each inside the plane.

    Returns:
        The ``(n,)`` interpolated samples.
    """
    height, width = plane.shape
    x = np.clip(columns, 0.0, width - 1.0)
    y = np.clip(rows, 0.0, height - 1.0)
    left = np.floor(x).astype(int)
    top = np.floor(y).astype(int)
    right = np.minimum(left + 1, width - 1)
    bottom = np.minimum(top + 1, height - 1)
    fx = x - left
    fy = y - top
    return (
        plane[top, left] * (1.0 - fx) * (1.0 - fy)
        + plane[top, right] * fx * (1.0 - fy)
        + plane[bottom, left] * (1.0 - fx) * fy
        + plane[bottom, right] * fx * fy
    )

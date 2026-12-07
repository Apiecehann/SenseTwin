"""Installing a mount's stated lens on a live camera sensor.

The ray grid for the Warp tracer, and the resample plan for a backend that reads the camera prim instead.
One call site (:func:`install_stated_lens`) branches on the backend's spec and never on its name.
"""

from __future__ import annotations

import math

import warp as wp

from sensetwin.sensors.vision.camera_mount import CameraMount
from sensetwin.sensors.vision.camera_optics import LENS_ATTRIBUTE, InstalledLens, ResamplePlan
from sensetwin.sensors.vision.lens import LensModel, covering_pinhole, needs_resample, pixel_map
from sensetwin.sensors.vision.rays import RayGrid, camera_rays, ray_grid
from sensetwin.sensors.vision.renderers import LENS_RAYS, LENS_RESAMPLE, RENDERER_NEWTON_WARP, RendererSpec


WARP_RENDERER_TYPE: str = RENDERER_NEWTON_WARP
"""The renderer type whose frames a mount's rays decide [-].

``RendererCfg.renderer_type``, the upstream field that selects a backend: the value :func:`camera_cfg` defaults to and
the only one that reads ``RenderData.camera_rays``. Named here because :func:`install_lens` has to know whether the
rays it is about to hand over are the ones the renderer uses. It is
:data:`sensetwin.sensors.renderers.RENDERER_NEWTON_WARP` under this module's older name, so a reader of
:func:`install_lens` sees which backend it is about.
"""


def install_lens(camera: object, mount: CameraMount) -> RayGrid:
    """Hands a mount's rays to the renderer behind a live camera sensor, replacing the pinhole it would generate.

    The renderer's ray grid is a *cache*, and the mount's lens is what should fill it: Isaac Lab's Newton backend
    computes pinhole rays once, on the first pose update, from the prim's focal length and the image height, and keeps
    them for the run (``newton_warp_renderer.py``: ``if self.camera_rays is None``). Assigning the grid before the
    camera's first frame is what makes the frame the mount's, and the assignment survives because that same guard then
    never fires again. It is immune to *when* it runs — before or after that first update — for the same reason.

    **The lens is left on the sensor, not only in the renderer.** A frame is read from the sensor, so the grid — and the
    mask of the pixels it has no ray for, built here once and on the renderer's own device — is what
    :func:`frame_buffer` masks with (:class:`InstalledLens`). A lens that covers every pixel stores ``blank=None`` and
    costs nothing from then on.

    Args:
        camera: The camera sensor the scene built for this mount, i.e. ``env.scene["camera_wrist"]``.
        mount: The mount the sensor was built from.

    Returns:
        The grid that was installed, so a caller can report what the frames are.

    Raises:
        TypeError: If the camera's renderer is not the Warp ray tracer. Its frames come from the prim's pinhole, so
            rays handed to it would be ignored and the run would record a different camera than the mount declares.
        RuntimeError: If the camera has not been initialized, or its render data does not hold the ray grid the frames
            are drawn from — the upstream attribute :func:`install_lens` writes.
    """
    render_data = getattr(camera, "_render_data", None)
    if render_data is None:
        raise RuntimeError(
            f"camera {mount.name!r} has no render data yet, so there is nothing to hand its rays to; a lens is "
            f"installed after the scene is built (the sensor creates its render data when it initializes)"
        )
    renderer = getattr(camera, "_renderer", None)
    renderer_type = getattr(getattr(renderer, "cfg", None), "renderer_type", None)
    if renderer_type != WARP_RENDERER_TYPE:
        raise TypeError(
            f"camera {mount.name!r} is rendered by {renderer_type!r} and not by {WARP_RENDERER_TYPE!r}, whose rays come "
            f"from the camera prim: its image is a pinhole whatever this mount's lens says, so the lens is not "
            f"installed and {type(renderer).__name__} keeps drawing the prim. A mount with a lens other than a centred, "
            f"undistorted pinhole needs Newton's Warp ray tracer, or a backend that is *resampled* into the mount's lens "
            f"instead (`sensetwin.sensors.camera.install_resample`, docs/sensors_and_calibration.md)"
        )
    rays = getattr(render_data, "camera_rays", None)
    if rays is None or tuple(rays.shape) != (1, mount.height, mount.width, 2):
        raise RuntimeError(
            f"camera {mount.name!r} draws its frames from a ray grid of shape "
            f"{None if rays is None else tuple(rays.shape)} and its mount is {mount.width}x{mount.height}: the rays a "
            f"lens belongs in are per pixel, so a grid of another shape is not this mount's"
        )
    device = getattr(getattr(render_data, "newton_sensor", None), "model", None)
    device = getattr(device, "device", None)
    grid = ray_grid(mount.lens)
    render_data.camera_rays = camera_rays(mount.lens, device=device)
    blank = None if not grid.outside else wp.array(~grid.inside, dtype=wp.bool, device=device)
    setattr(camera, LENS_ATTRIBUTE, InstalledLens(grid=grid, blank=blank))
    return grid


def install_resample(camera: object, mount: CameraMount) -> LensModel | None:
    """Leaves on a live camera sensor the plan that delivers a mount's lens from the pinhole its prim can carry.

    The other route a stated lens takes (:data:`sensetwin.sensors.renderers.LENS_RESAMPLE`), for a renderer that reads a
    camera prim: it is given a lens only as the pixels it draws, so the prim carries a **covering pinhole** wide enough
    to contain the mount's whole frame (:func:`~sensetwin.sensors.lens.covering_pinhole`, which
    :func:`camera_cfg` authored) and every pixel the frame is read at is sampled from the one the mount's own ray lands
    on (:func:`~sensetwin.sensors.lens.pixel_map`). :func:`frame_buffer` is what applies it.

    **Nothing is installed for a lens the prim states exactly.** A centred, ideal pinhole needs no covering and no
    resample: this returns ``None``, leaves no plan on the sensor, and every reader sees the renderer's own frame
    untouched — which is what keeps an ``ovrtx`` run that names no lens exactly what it was.

    **The map is computed here and uploaded on the first frame read.** The host-side map needs nothing but numpy, so a
    scene with a camera nobody reads pays for two arrays and no GPU work at all (:class:`_DeviceMap`).

    Args:
        camera: The camera sensor the scene built for this mount, i.e. ``env.scene["camera_wrist"]``.
        mount: The mount the sensor was built from.

    Returns:
        The plan that was installed, or ``None`` for a lens the prim states exactly.

    Raises:
        ValueError: If the mount's lens cannot be covered by a pinhole this tier will draw — orthographic, or wider than
            :data:`~sensetwin.sensors.lens.MAX_COVER_HALF_ANGLE_DEG`.
        RuntimeError: If the prim this camera was authored with does not carry the covering pinhole the plan assumes.
            That is a bug here rather than a machine's answer — :func:`camera_cfg` is the only thing that authors it —
            and it is checked rather than assumed so the two computations cannot drift apart in silence.
    """
    target = mount.lens
    if not needs_resample(target):
        return None
    source = covering_pinhole(target)
    stated = getattr(getattr(getattr(camera, "cfg", None), "spawn", None), "focal_length", None)
    aperture = getattr(getattr(getattr(camera, "cfg", None), "spawn", None), "horizontal_aperture", None)
    if stated is not None and aperture:
        authored = float(stated) / float(aperture) * target.width
        if not math.isclose(authored, source.focal_px, rel_tol=1e-6, abs_tol=1e-9):
            raise RuntimeError(
                f"camera {mount.name!r} was authored with a pinhole of {authored:.4f} px and the covering pinhole its "
                f"{target.mode!r} lens needs is {source.focal_px:.4f} px: the prim and the resample plan disagree about "
                f"what is being drawn, which would deliver a frame of the wrong camera (sensetwin.sensors.camera is the "
                f"only thing that authors either)"
            )
    columns, rows, seen = pixel_map(source, target)
    plan = ResamplePlan(source=source, target=target, columns=columns, rows=rows, seen=seen)
    setattr(camera, LENS_ATTRIBUTE, InstalledLens(grid=None, resample=plan))
    return plan


def install_stated_lens(camera: object, mount: CameraMount, spec: RendererSpec) -> RayGrid | LensModel | None:
    """Hands a camera the lens its mount states, by whichever route the backend it renders with takes one.

    The one call site for the tier's two installers, and the reason a caller does not branch on a backend's name: the
    *route* is a field of the backend's spec (:attr:`sensetwin.sensors.renderers.RendererSpec.lens`), asked here once
    (:data:`~sensetwin.sensors.renderers.LENS_RAYS`, :data:`~sensetwin.sensors.renderers.LENS_RESAMPLE`), and a backend
    that takes no lens at all is a name that never reaches this function — its task config refuses a stated lens before
    a scene is built.

    Args:
        camera: The camera sensor the scene built for this mount, i.e. ``env.scene["camera_wrist"]``.
        mount: The mount the sensor was built from.
        spec: The backend's spec.

    Returns:
        What was installed: the grid for a tracer, the plan for a resampling backend, or ``None`` for a lens the prim
        states exactly.

    Raises:
        ValueError: If the backend's spec carries a lens route this module does not implement.
        TypeError: From :func:`install_lens`, if the camera's live renderer is not the backend the spec names.
    """
    if spec.lens == LENS_RAYS:
        return install_lens(camera, mount)
    if spec.lens == LENS_RESAMPLE:
        return install_resample(camera, mount)
    raise ValueError(
        f"the {spec.name!r} renderer takes no stated lens (RendererSpec.lens is {spec.lens!r}), so there is no route to "
        f"install one by; this is a bug in the spec table rather than a statement a run made"
    )

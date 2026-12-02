"""Camera mounts: where a camera sits on a body, which way it looks, and what its lens does.

Module 04's camera half, next to :mod:`hardware.sensors.contact`. A camera is two things here — a **rigid transform**,
on a parent body or in the world — and a **lens**, and every number in this file is one of the two.
:func:`camera_cfg` then turns a mount into the upstream camera config: the transform becomes ``CameraCfg.offset``, the
lens becomes the ``PinholeCameraCfg`` on ``CameraCfg.spawn``.

**The lens is a whole lens, and it lives in its own module.** :mod:`hardware.sensors.lens` holds the projection mode,
the focal length over the sensor width, the field of view it implies, the principal point and the distortion
coefficients, and implements every one of the eight modes it names. A mount carries one as :attr:`CameraMount.lens` and
reads the four numbers it used to own — :attr:`~CameraMount.width`, :attr:`~CameraMount.height`,
:attr:`~CameraMount.focal_length`, :attr:`~CameraMount.horizontal_aperture` — back off it, so "a mount is a transform
and a lens" is now literally what the dataclass is rather than a claim in a docstring.

**Every projection is drawn by the ray tracer, because the tracer takes rays.** Newton's Warp backend is this
framework's only renderer, and it does not generate its own rays: ``SensorTiledCamera.update`` and
``RenderContext.render`` take a ``camera_rays`` array — one origin and one direction per pixel, in the camera's own
frame — and the pinhole generator Newton ships is a convenience, not the interface. Isaac Lab's Newton renderer calls
it once per camera, from ``intrinsics[:, 1, 1]``, and caches the result on the render data
(``newton_warp_renderer.py``: ``if self.camera_rays is None``). So a mount may carry any lens, and
:func:`install_lens` replaces that pinhole grid with the mount's own, built by :mod:`hardware.sensors.rays` through the
same projection arithmetic the rest of the framework uses.

**A frame the lens has no rays for is drawn, with those pixels black.** A sensor sampling past its own projection's
domain — a fisheye whose image circle is smaller than the sensor — has pixels that are not directions at all, and the
tracer cannot be told to shoot nothing: a ray is one direction per pixel and a miss is the renderer's clear colour, not
black. So the region is masked where a frame lives rather than where it is copied: :func:`install_lens` keeps the grid
and the mask on the sensor (:class:`InstalledLens`), :func:`frame_buffer` zeroes the colour of every pixel the grid has
no ray for, and :func:`frames_from_sensor` zeroes the same pixels of the depth plane, whose miss sentinel is already
0.0 m. Every reader therefore sees one frame — the MDP's own kernel, the recording, a video and the camera diagnostic
included — and a lens that covers every pixel allocates no mask and launches no kernel.
:func:`~hardware.sensors.rays.limitation` says how much of the frame that is, and a run prints it per view.

**A lens is a per-camera statement, and the run-wide one is only a default.** :func:`camera_mounts` takes a projection
and an angle that apply to every declared camera, *and* one entry per camera (``hardware.sensors.kinds.SensorCfg``) whose every field
overrides the run-wide one for that view alone — its projection, its angle, its resolution, its distortion and the widest
angle it is modelled for. That is not two ways of saying one thing: a run whose wrist camera is a 200-degree fisheye
beside a 58-degree scene pinhole cannot be stated run-wide at all, and it is one *dataset's* worth of difference. The
entry always wins, so an override means one thing.

**A run states what carries a camera, where it stands on it, and what it looks through, and it states all of it.** The
same entry carries three things: ``bind``, the frame the camera is bolted to (:attr:`CameraMount.bind`); ``frame``, whose
axes the placement is stated in; and ``eye``, a ``lookat`` point and an ``up`` hint — :attr:`CameraMount.position`,
:attr:`CameraMount.forward` and :attr:`CameraMount.up` — which :func:`camera_mounts` applies too, in :func:`_placed`.
**None of them is inherited**: this tier carries no camera, so an entry that leaves one out is refused by name
(:func:`_mount_from_entry`), and ``docs/04-hardware`` §13.1 is where the two mounts the shipped sheet states, and the
frame shares they were measured at, are. An entry's ``eye`` is absolute rather than a delta from anything, and its
``clipping_range`` is its own — the shipped wrist entry's 57.4 mm is the far side of the palm that lens sits *inside*,
which is not a fact about a camera somewhere else, so an entry that states no range is given
:data:`CAMERA_CLIPPING_RANGE`.

**A bind is a prim, and it is the whole of what "attached" means.** The camera prim is spawned *under* the frame the run
names (:func:`camera_prim_path`), and the sim then composes the two transforms every time the camera's pose is read —
which is why binding a camera to a body is a statement of the scene graph rather than a number this module maintains.
``world`` (or nothing) is the environment itself, so a world-fixed camera is the same mechanism with the identity
parent. A frame is named *relative to the environment*: ``Robot/panda_hand`` is the hand body, ``Table`` is the table.

**``frame`` says whose axes the placement is in, and it is the difference between bolted and levelled.** ``relative``
states the placement in the bound frame's own axes, so the camera rolls with the body it is bolted to; ``absolute``
states it in the world's axes, so the camera rides the bind's *position* and keeps its own orientation — a levelled
mount, which is what a camera on a moving arm wants when the horizon is the point. The second cannot be a static prim
offset, because the bound frame's rotation enters it: it is written before every frame is read
(:func:`install_level`, :func:`level_camera`), which is where the pose is taken. Beside ``bind: world`` the two are the
same statement — the world's axes are the world's — and both are the identity.

**Two placements, one renderer.** ``CameraCfg.spawn`` carries the mount's ``focal_length`` and ``horizontal_aperture``
because a USD camera prim is authored from them: the scene has a real camera prim with real numbers on it, and the
tracer is *given* the mount's rays rather than reading the prim. :func:`install_lens` therefore refuses a camera whose
renderer is not the Warp tracer rather than handing it rays it would ignore: with the rays installed the prim's two
numbers no longer decide the picture, and a backend that reads the prim would draw a different camera under the mount's
name.

**A backend that can only be given a pinhole gets one wide enough, and the frame is resampled into the mount's lens.**
A prim states a focal length over a sensor width and nothing else, so the lenses it *is* are the centred ideal pinholes
(:func:`~hardware.sensors.lens.needs_resample`). Rather than refuse every other lens, a backend whose spec says it
resamples (:data:`hardware.sensors.renderers.LENS_RESAMPLE` — ``ovrtx``) is authored with the **covering pinhole** that
contains the mount's whole frame and the frame is moved into the mount's lens where it is read
(:func:`install_resample`, :func:`_resample_lens`). The cost is a sampling one and it is stated rather than hidden: a
pinhole spends its pixels by ``tan`` where a fisheye spends them by the angle, so the mount's **centre** is drawn from
a region ``sec^2`` of the covering half angle smaller in area
(:func:`~hardware.sensors.lens.cover_magnification`), and past
:data:`~hardware.sensors.lens.MAX_COVER_HALF_ANGLE_DEG` the lens is refused with both angles named instead. A centred,
ideal pinhole is its own covering pinhole and needs no resample at all, so the shipped mounts are untouched by this.

**Which camera produces a frame, and which does not.** ``CameraCfg.renderer_cfg`` has upstream's own default — the RTX
backend, built from a Kit app's runtime — so a camera that does not *name* a renderer selects a backend by accident.
:func:`camera_cfg` names one explicitly: Newton's Warp ray tracer (``newton_warp``) unless the caller names another,
which is the backend the mount's lens is installed into as a **ray grid** and the one every number in this repository was
measured with. The second backend this tier carries — ``ovrtx``, Omniverse RTX through ``isaaclab_ov`` — is opt-in and
gives up something for its shading: it reads the camera prim rather than the mount's rays, so a stated lens reaches it as
a resample rather than as optics, and it produces colour alone (:mod:`hardware.sensors.renderers`,
``docs/04-hardware`` §10, §12). **Which backend a *camera of a run* is drawn by is a per-entry statement**
(``SensorCfg.renderer``, ``docs/02-tasks`` §13): :class:`CameraKind` reads the entry's own field and falls back on the
run's, so two cameras of one environment are two backends and each is built here from the name it resolved.

**What a mount does not carry, and why it is a separate function.** ``data_types`` and ``update_period`` are properties
of a *recording*, not of a camera: which outputs a run wants, and whether a read is a request for the newest frame or
something a clock may decline. They live in :func:`camera_cfg` with defaults that are the tier's own numbers, so a task
that wants a different cadence says so once — and the tier's own answer to the second is **none**
(:data:`CAMERA_UPDATE_PERIOD`), because a schedule that can skip a read is a frame that is not of the state it is
attached to.

**The wrist camera's offset is measured, not chosen.** Three numbers from the live articulation
(one full top-down cycle, all of them in the hand body's frame):

* the finger midpoint sits at ``(0, 0, 0.0584)`` — :data:`~hardware.robots.franka.FRANKA_FINGER_MIDPOINT_HAND_Z` —
  to within 0.1 mm on every step, so a camera bolted to the hand holds the same point in frame throughout;
* the object sits at ``(0.002, 0.000, 0.107)`` from the descent through the carry: **on** the approach axis, 107.3 mm
  from the hand origin and only 2 mm off it, to within 1 mm;
* the hand's own collision hull surrounds every mount that is not on that axis. Measured as the share of the frame the
  hand's own body covers, at the grasp: **0 %** from the axis, **76 %** from 60 mm to the side of the palm, **100 %**
  from 90 mm *behind* it — from behind the palm only the palm is drawn, because its far wall is the nearest surface the
  camera can see. So the mount is on the axis and inside the hull. Two mechanisms leave the view clear and neither takes
  the body out of the scene: the tracer draws past the hull's own faces (``enable_backface_culling``), and a backend that
  draws the prim is given a near plane beyond the hull, which is the range the shipped wrist entry declares
  (``docs/04-hardware`` §13.1).

The mount's position is 50 mm behind the finger midpoint, and that distance is a **framing** choice made against the
measured shares: at 30 mm behind it the object covers **82 %** of the frame and hides the jaws (7-10 %), at 70 mm the
object is down to **36 %** and the table takes 45 %, and at 50 mm the object holds **57 %** with the jaws at **19 %** and
the table at **24 %** — the object centred with both pads visible in the same frame, which is what the view is for.

**The tier carries no camera, and a task states its own.** A camera is an entry in the task config's ``sensors:`` block
(`docs/02-tasks` §13): a name, and the whole mount — the frame it is bolted to, where it stands in that frame, what it
aims at, which way is up, and its lens. The two mounts this project ships were measured here and now live as data in the
sheet that states them (``examples/configs/move-cup.yml``, ``docs/04-hardware`` §13.1): ``wrist``, the eye-in-hand view
above, and ``scene``, fixed in the world and framing the table. Wrist-only, scene-only, both, or a third camera of the
task's own are therefore statements in that block rather than flags on whichever tool happens to draw the frames.

**The scene camera is not the reference task's head camera, and the difference matters.** A *head* camera would be a
mount on the robot, and nothing has measured one — the reference task's tier is quoted in ``docs/04-hardware`` §4
as "head + wrist", and only the wrist half has numbers behind it. What is written down here is the camera the
state-drawn recordings have been made with since the first video, placed in the world instead: 1.96 m from the point
it aims at, 1.71 m of that horizontal and **29.59 degrees** above it. Its lens is that recording's field of view — 0.9
of the sensor width — written in the tier's ``focal_length``/``horizontal_aperture`` form; the pair is only ever read
as a ratio (:attr:`CameraMount.focal_px`), so 1.8 mm over 2.0 mm is **58.11 degrees** across, sampled at 480 px, and
the two numbers are not a physical sensor size.

**Every camera in this tier is 480 x 270, which is the reference tier's resolution** (``envs/_base_task.py`` and
``envs/move_cup.py``: both its head and its wrist camera are 480 x 270, ``data_types=["rgb", "depth"]``). The two
*views* are therefore one image shape, and a run that uses both produces tiles a model can stack. What is **not**
copied is the cadence's number: the reference sets ``update_period = 1/120`` because its control step is 1/120 s, so
its rule is *one frame per control step* — the rule this tier keeps too, by **reading** once per control step and
stating no schedule at all (:data:`CAMERA_UPDATE_PERIOD`), where a literal 1/120 or 1/30 here is a schedule that can
skip a read.

**This file is the face of the camera family.** The mount, the frames and the naming are
:mod:`hardware.sensors.camera_mount`; resolving a run's entry into a mount is :mod:`hardware.sensors.camera_resolve`;
the optics a live sensor holds and what they do to a rendered frame are :mod:`hardware.sensors.camera_optics`; a
levelled mount's pose is :mod:`hardware.sensors.camera_level`; the upstream config and the sensor kind are
:mod:`hardware.sensors.camera_config`; and installing a stated lens on a live sensor is
:mod:`hardware.sensors.camera_install`. Every name above is re-exported here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sensetwin.sensors.vision.camera_config import CAMERA_DATA_TYPES, CAMERA_UPDATE_PERIOD, CAMERA_KIND, CameraKind, _prim_optics, camera_cfg
from sensetwin.sensors.vision.camera_install import WARP_RENDERER_TYPE, install_lens, install_resample, install_stated_lens
from sensetwin.sensors.vision.camera_level import LEVEL_ATTRIBUTE, CameraLevel, install_level, level_camera
from sensetwin.sensors.vision.camera_mount import BIND_FIELDS, BIND_WORLD, CAMERA_CLIPPING_RANGE, CAMERA_ENTITY_PREFIX, FRAME_ABSOLUTE, FRAME_RELATIVE, FRAMES, PLACEMENT_FIELDS, ROBOT_PRIM_NAME, ROBOT_PRIM_PATH, CameraMount, CameraPose, bind_segments, camera_entity_name, camera_orientation, camera_prim_path, _quaternion_from_matrix
from sensetwin.sensors.vision.camera_optics import LENS_ATTRIBUTE, InstalledLens, ResamplePlan, _DeviceMap, _blank_kernel, _blank_no_ray, _blank_no_ray_plane, _drawn_frame, _gather_kernel, _resample_lens, _upload, installed_lens, prim_frame
from sensetwin.sensors.vision.camera_resolve import _bind_path, _bound, _distortion_of, _field, _mount_from_entry, _placed, _vec3, camera_mounts, per_view

__all__ = [
    "BIND_FIELDS",
    "BIND_WORLD",
    "CAMERA_DATA_TYPES",
    "CAMERA_ENTITY_PREFIX",
    "CAMERA_KIND",
    "CAMERA_UPDATE_PERIOD",
    "FRAMES",
    "FRAME_ABSOLUTE",
    "FRAME_RELATIVE",
    "LENS_ATTRIBUTE",
    "LEVEL_ATTRIBUTE",
    "PLACEMENT_FIELDS",
    "ROBOT_PRIM_NAME",
    "ROBOT_PRIM_PATH",
    "CameraKind",
    "CameraMount",
    "CameraPose",
    "CameraLevel",
    "InstalledLens",
    "ResamplePlan",
    "bind_segments",
    "camera_cfg",
    "camera_entity_name",
    "camera_mounts",
    "camera_orientation",
    "camera_prim_path",
    "frame_buffer",
    "frame_rgb",
    "frames_from_sensor",
    "pre_render_ovrtx_cameras",
    "install_lens",
    "install_level",
    "install_resample",
    "install_stated_lens",
    "installed_lens",
    "level_camera",
    "per_view",
    "prim_frame",
    "to_nhwc",
]


def to_nhwc(image: Any) -> Any:
    """Returns an image buffer as ``(n, h, w, c)`` whatever layout it arrived in.

    The camera stores RGB as a three-channel *view* of the RGBA buffer it renders into, and which way round those axes
    sit is upstream's choice rather than this module's: this makes the frame's shape the caller's business without
    pinning the buffer's layout.

    Args:
        image: The image tensor or array, ``(n, h, w, c)`` or ``(n, c, h, w)``.

    Returns:
        The image with its channel axis last. A *view* rather than a copy, so the caller can still index it.
    """
    return image if image.shape[-1] in (3, 4) else image.permute(0, 2, 3, 1)


def frame_buffer(sensor: Any) -> Any:
    """Returns a camera sensor's colour output buffer, as the proxy the renderer writes into.

    The one place that knows *where* a rendered frame lives. On this stack that is ``data.output["rgb"]``: a **strided
    zero-copy view** of the camera's RGBA buffer — ``wp.array(ptr=rgba.ptr, shape=(n, h, w, 3), strides=(h*w*4, w*4,
    4, 1))``, built by ``CameraData.allocate`` — so the three channels are not contiguous and a caller that wants a
    dense array has to say so.

    **Reading this renders, but only a camera that is due.** ``sensor.data`` is lazy by upstream's design — "the sensor
    data is only updated when the user tries accessing the data" — so a read of a due camera produces a frame, and a read
    of one that is not hands back the buffer it already had. A camera is due at every read that follows a step, because
    it states no period of its own (:data:`CAMERA_UPDATE_PERIOD`) — so two reads with no step between them are **the same
    frame** under two names: a caller comparing two frames of one physics state marks the camera due itself
    (``tests/integration/test_appearance_mesh_cup.py``), and one comparing two states steps between them. That is what
    makes a caller's read correct without a separate update call, and it is why the one caller that runs inside a manager
    stage (:mod:`tasks.mdp.cameras`) declares that stage **not capturable**: a render's own bookkeeping reads a device
    mask back to the host, which CUDA refuses inside a capture.

    **The frame is masked as it is read, and resampled as it is read.** A lens whose sensor samples past its own
    projection has pixels with no ray, and the tracer drew the domain's edge across them; ``_blank_no_ray`` zeroes those
    pixels in the buffer it is about to hand back. And a backend that draws the camera prim drew a *covering pinhole*
    rather than the mount's lens, so ``_resample_lens`` delivers the frame through the mount's lens here — out of a
    buffer of this tier's own, so that a frame read twice is the same picture twice (``docs/04-hardware`` §12). Read
    through this function and the frame is the one the mount's lens saw, whichever route the backend takes to it.

    **A levelled camera is placed here too, for the same reason.** A mount stated in the world's axes on a frame that
    moves (:data:`FRAME_ABSOLUTE`) has no constant local transform, and the pose has to be written after the physics of
    the step it belongs to and before the read that takes it — which is exactly here, ahead of the ``data`` access below
    (:func:`level_camera`). Every reader of a frame goes through this function or through
    :func:`frames_from_sensor`, which levels first for the same reason, so no reader can forget it; a camera that is not
    levelled costs one attribute lookup.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``.

    Returns:
        The colour output buffer, updated if the sensor was due, with the pixels the lens has no ray for zeroed — the
        sensor's own, or the delivered buffer where a lens was resampled into.

    Raises:
        RuntimeError: If the sensor has no data yet, or no ``"rgb"`` output — the second being a camera whose
            ``data_types`` does not ask for colour, which renders nothing this framework can put in a picture.
    """
    buffer, lens = _drawn_frame(sensor)
    return _resample_lens(buffer, lens)


def frame_rgb(sensor: Any) -> Any:
    """Returns a camera sensor's newest colour frame as ``(n, h, w, 3)`` uint8, on the sensor's own device.

    A view and not a copy — of the buffer, and of the channels, since the colour output is a three-channel view of an
    RGBA one. Everything that *reads a frame* goes through here or through :func:`frame_buffer`: the MDP term that puts
    it in an observation, the recording's own frame log, and the diagnostic tool.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``.

    Returns:
        The colour frame, ``(n, h, w, 3)`` ``uint8``. Nothing is copied and nothing is moved to the host.
    """
    return to_nhwc(frame_buffer(sensor).torch)[..., :3]


def pre_render_ovrtx_cameras(env: Any, views: Sequence[str]) -> None:
    """Batch-render outdated cameras sharing a MultiViewOVRTXRenderer in one `ovrtx.step()` call."""
    groups: dict[int, tuple[Any, list[Any]]] = {}
    for view in views:
        cname = camera_entity_name(view)
        try:
            sensor = env.scene[cname]
        except Exception:
            continue
        renderer = getattr(sensor, "_renderer", None)
        if renderer is None or not hasattr(renderer, "render_products_batch"):
            continue
        rd = getattr(sensor, "_render_data", None)
        outdated = getattr(sensor, "_is_outdated", None)
        if rd is None or outdated is None:
            continue
        try:
            if not bool(sensor._env_mask_has_any(outdated)):
                continue
        except Exception:
            continue
        rid = id(renderer)
        if rid not in groups:
            groups[rid] = (renderer, [])
        groups[rid][1].append(sensor)

    if not groups:
        return

    from isaaclab.sensors.sensor_base import update_outdated_envs_kernel
    from isaaclab.sim import SimulationContext
    import warp as wp

    sim_ctx = SimulationContext.instance()
    step_count = int(sim_ctx.get_physics_step_count()) if sim_ctx is not None else 0

    for renderer, sensors in groups.values():
        if len(sensors) < 2:
            continue
        for sensor in sensors:
            level_camera(sensor)
            mask = sensor._is_outdated
            if getattr(sensor.cfg, "update_latest_camera_pose", False):
                sensor._update_poses(env_mask=mask, frame_op=0)
            else:
                sensor._update_camera_state(env_mask=mask, frame_op=0)
        if sim_ctx is not None:
            sim_ctx.render_context.update_transforms(step_count)
        else:
            renderer.update_transforms()
        rendered = renderer.render_products_batch([s._render_data for s in sensors])
        if rendered is None:
            rendered = {s._render_data.product for s in sensors}
        for sensor in sensors:
            if sensor._render_data.product not in rendered:
                # Keep frame counter, pose timestamp, and _is_outdated untouched so stale RGB is never paired with new depth/pose!
                continue
            sensor._update_camera_state(env_mask=sensor._is_outdated, frame_op=1)
            renderer.read_output(sensor._render_data, sensor._data)
            wp.launch(
                update_outdated_envs_kernel,
                dim=sensor._num_envs,
                inputs=[sensor._is_outdated, sensor._timestamp, sensor._timestamp_last_update],
                device=sensor._device,
            )


def _resolve_env_ids(
    env_ids: Sequence[int] | None,
    num_envs: int,
) -> slice | list[int]:
    if env_ids is None:
        return slice(None)
    selected = tuple(int(env) for env in env_ids)
    if not selected:
        raise ValueError("env_ids must select at least one environment")
    if len(set(selected)) != len(selected):
        raise ValueError("env_ids must not contain duplicates")
    invalid = [env for env in selected if not 0 <= env < num_envs]
    if invalid:
        raise ValueError(
            f"env_ids {invalid} are outside a camera batch of {num_envs}"
        )
    return list(selected)


def frames_from_sensor(
    sensor: Any,
    *,
    env_ids: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Returns a camera sensor's newest frame as host arrays: colour, and depth when it was asked for.

    The host-side half of the contract above: :func:`frame_rgb` stays on the device and hands back a view, and this
    copies one frame to numpy for a caller that wants pixels in memory — the recording's frame log, the video writer,
    and the camera diagnostic. One place, because "which axis is the channel on" and "is depth metres" are the kind of
    question that is answered differently in three places until a picture looks wrong.

    **Reading this renders the camera**, as every read does (:func:`frame_buffer`): a due sensor produces its frame
    during the read rather than before it. **The camera is also levelled before that read** (:func:`level_camera`), for
    the same reason it is written there: the pose is taken by the read, so a levelled mount's pose has to be on the prim
    *before* ``sensor.data`` is touched — and this function touches it first, which is why the levelling is not left to
    :func:`frame_buffer` alone.

    **The depth plane is masked where the colour is.** A pixel the lens has no ray for has no depth either, and it is
    written as 0.0 m — the renderer's own miss sentinel, so an analysis that masks misses out of a depth statistic
    already excludes it. Colour is masked in the buffer (:func:`frame_buffer`), because the MDP reads that on the
    device; this is the same mask applied to the half that only ever arrives here.

    Args:
        sensor: The camera sensor, i.e. ``env.scene["camera_wrist"]``.
        env_ids: Environments to copy, in output order. ``None`` copies the
            whole batch. Selection happens on the device before transfer.

    Returns:
        ``(rgb, depth)``: the colour frame as ``(n, h, w, 3)`` ``uint8``, and the ray-hit depth as ``(n, h, w)``
        ``float32`` [m] — or ``None`` when the sensor was not asked for depth
        (:data:`CAMERA_DATA_TYPES` asks for it, so a shipped camera always returns one).
    """
    level_camera(sensor)
    data = sensor.data
    rgb_device = frame_rgb(sensor)
    depth_buffer = data.output.get("depth")
    depth_device = None
    if depth_buffer is not None:
        depth_device = depth_buffer.torch
        if depth_device.dim() == 4:
            depth_device = depth_device[..., 0]
    selected = _resolve_env_ids(env_ids, int(rgb_device.shape[0]))
    rgb = rgb_device[selected]
    depth = None if depth_device is None else depth_device[selected]
    lens = installed_lens(sensor)
    return (
        rgb.to("cpu").numpy().astype(np.uint8),
        None
        if depth is None
        else _blank_no_ray_plane(
            depth.to("cpu").numpy().astype(np.float32),
            lens,
        ),
    )

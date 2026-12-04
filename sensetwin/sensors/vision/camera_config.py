"""What a camera entry becomes upstream, and the kind that builds it.

The upstream ``CameraCfg`` a mount turns into, the output kinds and cadence a recording is stated with, and
the ``kind: camera`` row of the sensor registry. It is the entry point a task's scene and the framework's
resolver both go through.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sensetwin.sim.backends import CameraCfg, PinholeCameraCfg

from sensetwin.sensors.vision.camera_mount import CameraMount, camera_entity_name, camera_orientation, camera_prim_path
from sensetwin.sensors.vision.camera_resolve import camera_mounts
from sensetwin.sensors.vision.isp import normalize_isp
from sensetwin.sensors.kinds import CAMERA_FIELDS, ROLES, SensorCfg, SensorKind
from sensetwin.sensors.vision.lens import LensModel, covering_pinhole, needs_resample
from sensetwin.sensors.vision.renderers import LENS_RESAMPLE, RENDERER_NEWTON_WARP, WARP_DATA_TYPES, RendererSpec, check_data_types, renderer_cfg_for, renderer_spec


CAMERA_DATA_TYPES: tuple[str, ...] = WARP_DATA_TYPES
"""What a camera in this tier produces under its **default** renderer [-].

Both, because that is the tier the task carries: an RGB-D camera pair is what a demonstration dataset is made of. The
Newton Warp renderer also implements normals, albedo, HDR colour and instance
segmentation; the default asks for none of them because an output nobody reads
costs a buffer and a kernel per frame. `record_hdr` opts one camera into HDR.

**A second backend produces less, and says so.** The pair is the *default* renderer's — ``newton_warp``'s — and the
RTX backend an opt-in run may name produces colour alone, one output per render product. Which kinds a backend can
actually produce is :func:`hardware.sensors.renderers.check_data_types`, and a run that asks the RTX backend for depth
is refused there rather than handed a plane of zeros (``docs/04-hardware`` §10).
"""

CAMERA_UPDATE_PERIOD: float = 0.0
"""How often a camera refreshes **of its own** [s] — on no schedule at all, because a read is a request for a frame.

Deliberately ``0.0``, and deliberately not the run's own cadence, which is what this was. Upstream is *lazy* on this
tier: the scene's ``lazy_sensor_update`` is upstream's default ``True``, so ``SensorBase.update`` only advances a clock
and a camera's buffers are filled where its data is asked for. Keeping a schedule on top of that buys nothing and can
cost the read itself, because the schedule is a **float32** clock compared against the period
(``isaaclab.sensors.kernels.update_timestamp_kernel``, with a **1e-6** epsilon) and the scene hands every sensor the
run's **physics** step: measured, **20** calls of **1/600 s** per camera per control step. With the period set to the
run's **1/30 s** — exactly the interval between two reads — the window at a read is the difference of two absolute
float32 timestamps already **~4 s** into the run, where the ulp is **4.8e-7 s**. Measured at control step **122** the
window was **0.033330917 s** against the period's **0.033333335 s**, **2.4e-6 s** short: ``_is_outdated`` stayed false,
``Camera._update_buffers_impl`` returned at its first line, and the read handed back the frame it already had —
**60 of 240** reads, every second control step from **122** on, byte-identical pictures while the hand moved up to
**11.7 mm** between the two states they were attached to, which is the pad's read one kind over (**60 of 240**, the same
clock). The point is not what keeping a period costs: it is that a schedule *can* skip a read, and a frame that is not
of the state it is attached to is a dataset defect no picture shows (``tests/integration/test_camera_render.py``,
``tests/hardware/test_camera_cfg.py``).

So a camera is outdated at every read that follows a step, which is what a reader means by asking. A lazy camera draws
where its frame is **read** and never per physics step, so 0.0 adds no render anywhere else either — measured on one
environment at 480 x 270, counting the camera's own frame counter over 240 control steps, a camera at 0.0 rendered
**240 of 240** reads (and **480 of 480** reads inside the step when both views were observed) against **180** and **360**
at 1/30, so the renders 0.0 adds are exactly the ones a skipped read was missing: a read that draws costs **2.1 ms**
wrist and **1.5 ms** scene against **0.7 / 0.6 ms** for one that reuses the buffer
(``tests/integration/test_camera_render.py`` holds both halves of the count). Two reads with no physics step between
them are still **one** frame, because the read that drew it is the one that clears the flag. A backend that schedules
its own drawing (``ovrtx``, through the sim's render interval) may still decline to draw; this states what the *sensor*
is due, and a reader that wants a frame is a read that renders. An entry may state a period of its own — a file is
allowed to ask for a slower read — and the *run's* cadence is a statement about what the run reads, not about when a
sensor draws (:data:`hardware.sensors.tactile.PAD_UPDATE_PERIOD` is the pad's answer to the same clock).
"""


def _prim_optics(spec: RendererSpec, mount: CameraMount) -> LensModel:
    """Returns the lens a mount's camera **prim** is authored with, for the backend this camera is built for.

    The mount's own for a backend that is handed the mount's lens, and the covering pinhole for one that draws a pinhole
    and is resampled into the mount's lens afterwards (:data:`~hardware.sensors.renderers.LENS_RESAMPLE`). The two
    agree where they overlap: a centred, ideal pinhole solves back to itself as its own covering pinhole, so the
    shipped mounts get the same numbers either way and only a lens the prim cannot state changes the prim.

    Args:
        spec: The backend's spec, which is what says how a stated lens reaches it.
        mount: The mount whose prim is being authored.

    Returns:
        The lens to author the prim from: the same projection the frame will be read through once a resample plan is
        installed.

    Raises:
        ValueError: If the mount's lens cannot be covered by a pinhole this tier will draw — it is orthographic, or its
            frame reaches wider than :data:`~hardware.sensors.lens.MAX_COVER_HALF_ANGLE_DEG`. The mount is named,
            because the lens' own message is about the optics and a run needs to hear which camera it is about.
    """
    if spec.lens != LENS_RESAMPLE or not needs_resample(mount.lens):
        return mount.lens
    try:
        return covering_pinhole(mount.lens)
    except ValueError as exc:
        raise ValueError(f"camera {mount.name!r}: {exc}") from None


def _camera_kinds(
    spec: RendererSpec,
    data_types: Sequence[str] | None,
    record_hdr: bool,
) -> tuple[str, ...]:
    """Resolve default outputs and one camera's optional HDR request."""
    kinds = spec.data_types if data_types is None else check_data_types(
        spec.name,
        data_types,
    )
    if record_hdr and "rgb_hdr" not in kinds:
        return check_data_types(spec.name, (*kinds, "rgb_hdr"))
    return tuple(kinds)


def _camera_isp(kinds: Sequence[str], isp: Any) -> Any:
    """Normalize PPISP and require the LDR RGB target it produces."""
    isp_cfg = normalize_isp(isp)
    if isp_cfg is not None and "rgb" not in kinds:
        raise ValueError(
            "PPISP produces the camera's LDR RGB signal, so rgb must be one "
            "of the camera data types"
        )
    return isp_cfg


def camera_cfg(
    mount: CameraMount,
    *,
    env_prim_path: str = "{ENV_REGEX_NS}",
    renderer: str = RENDERER_NEWTON_WARP,
    data_types: Sequence[str] | None = None,
    isp: Any = None,
    record_hdr: bool = False,
    update_period: float = CAMERA_UPDATE_PERIOD,
    renderer_cfg: object | None = None,
) -> CameraCfg:
    """Returns the upstream camera config for a mount, rendered by the named backend.

    The mount becomes the upstream offset, spawn lens and clipping range.
    A ray backend is given the mount lens; a prim backend is authored with
    its covering pinhole and resampled while frames are read. The renderer
    name selects the backend config and its supported output kinds.

    Args:
        mount: The mount to build a camera for.
        env_prim_path: The environment's prim path, before ``{ENV_REGEX_NS}`` expansion.
        renderer: The renderer backend's registered name.
        data_types: Requested products, or ``None`` for the backend default.
        isp: PPISP discovery mode, concrete config or file mapping.
        record_hdr: Whether this camera also produces `rgb_hdr`.
        update_period: Seconds between rendered frames [s].
        renderer_cfg: An already-built camera renderer config.

    Returns:
        The camera config, ready to be placed in a scene.

    Raises:
        ValueError: If the renderer's name is not one this tier carries, or the requested output kinds are not ones
            that backend can produce.
    """
    spec = renderer_spec(renderer)
    kinds = _camera_kinds(spec, data_types, record_hdr)
    isp_cfg = _camera_isp(kinds, isp)
    near, far = mount.clipping_range
    optics = _prim_optics(spec, mount)
    return CameraCfg(
        prim_path=camera_prim_path(mount, env_prim_path=env_prim_path),
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(v) for v in mount.position),
            rot=camera_orientation(mount),
            convention="opengl",
        ),
        spawn=PinholeCameraCfg(
            focal_length=float(optics.focal_length),
            horizontal_aperture=float(optics.horizontal_aperture),
            clipping_range=(float(near), float(far)),
        ),
        data_types=list(kinds),
        width=int(mount.width),
        height=int(mount.height),
        update_period=float(update_period),
        # A body-mounted camera must refresh its pose or it renders the
        # startup hand position for the whole run.
        update_latest_camera_pose=True,
        isp_cfg=isp_cfg,
        renderer_cfg=renderer_cfg_for(renderer) if renderer_cfg is None else renderer_cfg,
    )


# ------------------------------------------------------------------------------------------------------------
# The camera kind: what a `kind: camera` entry is to the rest of the framework.
# ------------------------------------------------------------------------------------------------------------


class CameraKind(SensorKind):
    """The camera kind: a sensor whose entry is a whole mount, whose frames are recorded and may be observed.

    The row :func:`hardware.sensors.kinds.sensor_kind` hands back for ``kind: camera``. It adds to
    :class:`~hardware.sensors.kinds.SensorKind` the one thing only this tier knows: what a camera entry *becomes* — a
    :class:`~deps.CameraCfg` under the entity name :func:`camera_entity_name` builds, from the mount
    :func:`camera_mounts` resolves. The two roles are this kind's (:data:`~hardware.sensors.kinds.ROLE_OBSERVE`,
    :data:`~hardware.sensors.kinds.ROLE_RECORD`), and they are why a study's role file can decline a camera: a frame
    nobody reads still costs a render.
    """

    name = "camera"
    fields = CAMERA_FIELDS
    roles = ROLES

    def bind_frame(self) -> bool:
        """Whether this kind's ``bind`` names a frame of the scene: it does, and that is a camera's whole placement.

        A bind is the entity a mount hangs off (``Robot``, ``Table``, ``world``), so the binder resolves it against the
        scene before anything is built — which is how a mount stated for a frame this scene does not carry is a config
        error rather than a camera the sim spawns under a prim nobody meant.
        """
        return True

    def frames(
        self,
        sensor: Any,
        *,
        env_ids: tuple[int, ...] | None = None,
    ) -> Any:
        """Returns one camera's requested product map for a control step.

        Imported inside the call rather than at module scope, because the two halves of the camera tier import each
        other: this row is what a task config's entries are typed against, and ``hardware.sensors.camera`` is what reads
        a built sensor.
        """
        from sensetwin.sensors.vision.camera_products import (
            camera_products_from_sensor,
        )

        return camera_products_from_sensor(
            sensor,
            tuple(sensor.cfg.data_types),
            env_ids=env_ids,
        )

    def field(self, name: str) -> str:
        """Returns the scene entity one camera entry becomes: ``camera_<name>``.

        Args:
            name: The entry's own name [-].

        Returns:
            The scene field name, which is also the entity a frame is read from and the prim the camera is spawned at.

        Raises:
            ValueError: If the name cannot be one, which :func:`camera_entity_name` is what decides.
        """
        return camera_entity_name(name)

    def build(self, entry: SensorCfg, **context: Any) -> CameraCfg:
        """Returns the camera config one entry becomes, at the backend, lens and cadence it is drawn with.

        **The backend is the entry's own where it states one, and the run's otherwise.** ``renderer`` is a field of the
        entry like ``projection`` is, so the two statements resolve the same way: the run-wide one is the fallback an
        entry overrides for itself, and a run whose cameras name different backends is a run whose frames come from
        different renderers — one process, one scene, one frame per camera (`docs/04-hardware` §10).

        **The cadence is the kind's own, and the run's is not read.** ``update_period`` is handed here in the context [s]
        and ignored for an entry that states none: it is the cadence the *run* reads at, and a camera is read rather than
        scheduled, so the kind states :data:`CAMERA_UPDATE_PERIOD` instead and a read is of the state it is taken in. An
        entry that states a period of its own is honoured — a file is allowed to ask for a slower read — which is the same
        rule :meth:`hardware.sensors.tactile.TactileKind.build` follows.

        Args:
            entry: The camera entry; a whole mount, or :func:`camera_mounts` refuses what it leaves out.
            **context: The run's own statements — ``renderer`` (the backend a camera that names none renders with),
                ``projection``/``fov_deg`` (the run-wide lens an entry overrides) and ``update_period`` [s].

        Returns:
            The camera config, ready to be written into a scene as this entry's field.

        Raises:
            ValueError: If the backend's name is not one this tier carries, from :func:`camera_cfg`.
        """
        mount = camera_mounts(
            (entry,),
            projection=context.get("projection"),
            fov_deg=context.get("fov_deg"),
        )[0]
        return camera_cfg(
            mount,
            renderer=str(entry.renderer or context.get("renderer", RENDERER_NEWTON_WARP)),
            isp=entry.isp,
            record_hdr=bool(entry.record_hdr),
            update_period=CAMERA_UPDATE_PERIOD if entry.update_period is None else float(entry.update_period),
        )


CAMERA_KIND: CameraKind = CameraKind()
"""The camera kind, as the registry holds it [-]; see :class:`CameraKind`."""

"""The RTX backend as one context for every camera, with one render product per camera underneath.

Module 01's renderer half. ``hardware/sensors/renderers.py`` names the backends this tier carries and what each is
*given*; this is the one of them whose implementation this tier owns, and it is here rather than in ``hardware/``
because it needs the renderer's own API rather than a config class — the same reason :mod:`deps.visual` and
:mod:`deps.newton_sky` are here (``docs/01-dependencies`` §3, ``docs/04-hardware`` §10).

**One RTX renderer draws one camera, whatever it is handed.** ``OVRTXRenderer`` builds its render product, its camera
transform binding and its exported stage for the *first* camera that initialises it — ``create_render_data`` initialises
only while ``_initialized_scene`` is false — and ``render`` then reads ``self._render_product_paths[0]``. Upstream's
render context hands **one** instance to every camera whose ``RendererCfg`` compares equal, and this tier builds configs
that do compare equal, so a second view used to be drawn by the first view's product and had its own pose written into
the first view's binding. Nothing raised: the frame was the right shape and the wrong camera
(``docs/04-hardware`` §10).

**So this class is that instance, and it is one context with one render product per camera.** It is what upstream's
factory returns for the ``ovrtx`` name (:func:`install_ovrtx_backend` registers it), so the one
:class:`~isaaclab.renderers.base_renderer.BaseRenderer` the render context asks for **is** the one ``ovrtx.Renderer`` —
one RTX context, one exported stage, and one render product per camera inside it. Every call the context makes for a
camera — its per-camera setup, its render data, its output buffers, its pose, its frame, its teardown — is answered
about that camera, and a task that grows a third view therefore changes nothing above this line: it declares three
views, and a third product in one context is this class's business rather than its config's.

**A product per camera, and never one product naming several.** RTX splits a product that lists several cameras into
one tile per camera, which is the pattern the runtime's own tiled-rendering example uses — and it cannot carry this
tier's two views, because a product carries **one camera state**, taken from its first camera, and both the optics and
the near/far plane are part of it. Measured on the wheel's own test scene: two cameras identical except their near
plane read **111.3** and **216.2** of 255 alone, and in one product the second tile reads **14.8** from the near one and
**105.0** from the far one whichever order they are listed in — every tile drawn through the first camera's clipping
range. The wrist view exists because its mount starts seeing at **57.4 mm** and the scene view starts at 5 mm, so a
tiled pair is either the palm filling the wrist tile or a scene drawn from 57.4 mm
(``tests/integration/test_ovrtx_tiling.py``, ``docs/04-hardware`` §13.1). One product *per camera* is the shape that
keeps that state: measured, a product in a context that draws **two** of them comes back within the same-camera margin
the file uses — **5.0** of 255 — of the same camera rendered in a context of its own, and at least **five times**
nearer that than the other camera's frame, on two cameras more than **50** apart
(``tests/integration/test_ovrtx_tiling.py``).

**What one context costs, and it is paid twice.** Each product is a prim in the one exported stage, so the export
happens once and cannot happen when upstream calls :meth:`prepare_stage`: a camera states its own stage overrides in
``prepare_cameras`` and arrives one at a time, so the export waits for the first call that actually needs the context —
a pose or a frame — by which time every camera of a run exists, because a run builds its sensors before it steps. A
camera that arrives *after* the first frame therefore costs the stage loaded again, from a fresh context, with every
camera bound to it again: one product list is one stage. And the drawings share one runtime rather than one each, which
is the price of the shape: a two-view collection steps at **5.36** steps/s here against **8.06** steps/s with one
context per camera - about **1.5x** per step, measured minutes apart on this box. What it buys is the run finishing at
all, which the shape that held two live contexts did in **2** of the same **4** collections
(``docs/01-dependencies`` §11).

**And the one call this tier answers itself is the wait.** That backend renders through ovrtx's *synchronous* ``step()``,
which is ``step_async().wait().fetch()`` with ``wait()`` untimed, so a render whose operation never signals parks the
calling process for ever - ``docs/01-dependencies`` §11 measures one: the operation's own counters stay at
``Materials = 0/6`` with its progress at zero while the process burns about 5 cores with the GPU at 95 %.
:class:`_BoundedStep` stands where that context's own renderer stands and answers every call but ``step``, which it
bounds and polls, so a camera whose frame has stopped raises a ``RuntimeError`` naming the camera, its counters and the
runtime's log after :data:`STEP_BUDGET_S` - three times the round it bounds, by the same document's measurement -
instead of waiting for ever, and the context is never stepped again, because the enqueue after a stall is itself a call
that does not return.

**And a context is created, loaded and destroyed inside a window no other process may be in.** The runtime's device
state is shared by every process on the box, and a context appearing or disappearing inside a peer's use of that device
is what breaks it - not two contexts merely existing: measured with the wheel's own test scene, two processes each
*holding* a context and rendering beside each other ran **1441** and **1447** steps each, twice, and **80** contexts
created and destroyed by two processes strictly one after the other finished with both processes green, while **two**
processes each *cycling* 40 contexts finished only **12** of **18** processes - the rest dying with
`STATUS_HEAP_CORRUPTION` (0xC0000374) or an access violation (0xC0000005) whose crash metadata names ``shutdownRTX``,
both after ``[Error] [omni.rtx] Trying to copy from an upload buffer for an uninitialized sync scope``. So
:func:`device_guard` is held across a context's creation, its stage load and its first frame, and again across its
teardown: with that window taken, the same **18** processes finished **18** of **18**. The window is therefore the
*creation and destruction* rather than the context's life, which is why two runs may still hold contexts at once - and
why this is a machine-wide window rather than a per-process one. A window another process has left silent for
:data:`GUARD_STALE_S` is stolen, and one held past :data:`GUARD_WAIT_S` raises :class:`DeviceBusy` naming the path, so
a process killed inside the runtime costs the next one a wait rather than a corrupt device.

**What stays here, and what stands beside it.** The window above is held where it was: this file keeps the half of
:class:`MultiViewOVRTXRenderer` that builds the one context and takes the window over it, and every name the module
ever exported still resolves from it. What one camera's calls are routed by is :mod:`deps.ovrtx_context`, the product
text the one stage is loaded with is :mod:`deps.ovrtx_stage`, and the wait this tier answers itself is
:mod:`deps.ovrtx_step`.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# **usd-core's plugin registry has to be built before the RTX runtime publishes its own USD plugin paths.** Importing
# ``ovrtx`` points ``PXR_PLUGINPATH_NAME`` at the USD it bundles, and a process that builds a ``Usd.Stage`` *after* that
# can no longer find usd-core's own package resolvers: measured both ways round in one process, ``import ovrtx`` first
# makes ``Usd.Stage.CreateInMemory()`` fail with "Could not find plugin for package resolver Usd_UsdzResolver", and
# ``from pxr import Usd`` first makes the same call succeed. A scene build reports it as a layer it cannot read, which
# is a long way from the cause. Importing ``pxr`` first is the whole of the fix — the registry is built from the paths
# as they stand at import time — and it is here rather than at a call site because this module is what imports the
# runtime, so the order is this file's to guarantee rather than a caller's to remember.
import pxr.Usd  # noqa: F401  # before the RTX runtime, and that is the point

import numpy as np
import warp as wp

# The names are taken from the backend this class extends rather than from ``ovrtx`` directly: that module is what sets
# ``OVRTX_SKIP_USD_CHECK`` before it imports the runtime, and importing the runtime first would skip that.
from isaaclab_ov.renderers.ovrtx_renderer import (
    OVRTXRenderer,
    OVRTXRenderData,
    PrimMode,
    Semantic,
    _resolve_rtx_minimal_mode,
)
from isaaclab_ov.renderers.ovrtx_usd import _tiled_resolution, get_render_var_configs

logger = logging.getLogger(__name__)

__all__ = ["DeviceBusy", "MultiViewOVRTXRenderer", "device_guard", "install_ovrtx_backend"]

from deps.ovrtx_context import _MultiViewContext  # noqa: E402
from deps.ovrtx_stage import (  # noqa: E402
    ENV_0_PREFIX,
    _CameraRenderData,
    _Product,
    _camera_key,
    _product,
    _product_block,
    _product_path,
    _render_scope,
)
from deps.ovrtx_step import (  # noqa: E402
    STEP_BUDGET_S,
    STEP_POLL_S,
    _BoundedStep,
    _StepStalled,
    _last_fatal_line,
)

BACKEND_KEY: str = "ov"
"""The key upstream's renderer factory files this backend under [-].

``isaaclab.renderers.renderer`` maps ``RendererCfg.renderer_type`` to it (``"ovrtx" -> "ov"``) and imports the class
out of ``isaaclab_ov.renderers``, so registering under this key is what replaces upstream's renderer with this class.
"""


DEVICE_LOCK = Path(tempfile.gettempdir()) / "osl-ovrtx-device.lock"
"""Where the one-at-a-time window over the RTX device is held [path].

One directory per machine, created atomically, so the window is a name every process on the box can see rather than a
lock one of them has to be asked for. A process killed inside the runtime cannot remove it, which is what
:data:`GUARD_STALE_S` answers.
"""

GUARD_STALE_S = 180.0
"""How long a held window may go untouched before another process takes it as abandoned [s].

Above every window this tier takes - a context's creation, its stage load and its first frame, measured on this box at
**0.2-3** s each, and its teardown at **0.14-0.22** s - with room for a cold shader cache and for the
:data:`STEP_BUDGET_S` a stalled first frame is allowed. Three minutes of silence is a process that is gone, and what
being wrong costs is two live windows rather than one.
"""

GUARD_WAIT_S = 360.0
"""How long to wait for another process's window before raising [s].

Below ``pytest.ini``'s bound on a whole test (``timeout = 420``), so a window that is never released fails by name with
the path to remove rather than as a suite timeout.
"""


class DeviceBusy(RuntimeError):
    """Another process held the RTX device's window for longer than a window may take.

    Raised with the path as its own message, because what a reader needs is the name to remove rather than the reason.
    """


class _DeviceGuard:
    """The window one process at a time may create, load or destroy an RTX context in.

    **One directory, and re-entrant inside a process.** The window is claimed by creating :data:`DEVICE_LOCK`, which is
    atomic on every filesystem this runs on, and given up by removing it; a process that already holds it counts one more
    hold rather than waiting for itself, because a run that builds two contexts in one process is this tier's own case
    (:meth:`MultiViewOVRTXRenderer._ensure_loaded` tears one down and builds it again). What it is *not* re-entrant
    across is processes, which is the whole point: the device state the runtime keeps is the box's.
    """

    def __init__(self) -> None:
        self.held: int = 0
        """How many holds this process has outstanding [-]; the window is held while it is above zero."""

    def hold(self, wait_s: float = GUARD_WAIT_S, path: Path | None = None) -> None:
        """Takes the window, waiting for a peer's and stealing one that has gone silent.

        Args:
            wait_s: How long to wait for a live peer before raising [s].
            path: The directory the window is held as; ``None`` uses :data:`DEVICE_LOCK`, and a test names its own so
                that driving this never holds the window a run beside it is using.

        Raises:
            DeviceBusy: If a peer has held the window for `wait_s` without letting it go.
        """
        if self.held > 0:
            self.held += 1
            return
        lock = DEVICE_LOCK if path is None else path
        deadline = time.monotonic() + wait_s
        while True:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                try:
                    silent_s = time.time() - lock.stat().st_mtime
                except FileNotFoundError:  # the holder gave it up between the attempt and the stat
                    continue
                if silent_s > GUARD_STALE_S:
                    shutil.rmtree(lock, ignore_errors=True)
                    continue
                if time.monotonic() >= deadline:
                    raise DeviceBusy(
                        f"{lock} has been held for {silent_s:.0f} s without a touch, longer than any window this tier "
                        f"takes, so the process holding it died inside the RTX runtime and left it behind. Remove that "
                        f"directory to run on."
                    )
                time.sleep(0.05)
        self.held = 1

    def let_go(self, path: Path | None = None) -> None:
        """Gives the window up once, when the last hold this process has outstanding is done with it."""
        if self.held == 0:
            return
        self.held -= 1
        if self.held == 0:
            shutil.rmtree(DEVICE_LOCK if path is None else path, ignore_errors=True)


_DEVICE = _DeviceGuard()
"""The window this process has taken [-]; module-level because the window is the process's rather than one renderer's."""


@contextmanager
def device_guard(wait_s: float = GUARD_WAIT_S) -> Iterator[None]:
    """Holds the RTX device's one-at-a-time window for the length of the block.

    What the tier does around its own context (:meth:`MultiViewOVRTXRenderer._take_device`), for a caller that builds an
    ``ovrtx`` context of its own: ``tests/integration/test_ovrtx_tiling.py`` measures the runtime's tiling through the
    wheel's API directly, and a context built that way still appears and disappears on the same device.

    Args:
        wait_s: How long to wait for a live peer before raising [s].

    Yields:
        Nothing, for the length of the window.
    """
    _DEVICE.hold(wait_s)
    try:
        yield
    finally:
        _DEVICE.let_go()


class MultiViewOVRTXRenderer(_MultiViewContext, OVRTXRenderer):
    """The ``ovrtx`` backend: one RTX context, and one render product for every camera it is given.

    One instance is created per distinct :class:`~isaaclab.renderers.renderer_cfg.RendererCfg`, and upstream's render
    context hands that one instance to every camera whose config compares equal — so "how many contexts" is decided
    upstream and "how many products" is decided here, by how many cameras arrive, and never stated by the caller.
    """

    def _ensure_context(self) -> None:
        """Builds the one RTX context, by the vendored constructor, the first time this backend needs it.

        The vendored constructor is where a config becomes an ``ovrtx.Renderer`` — the log file, the log level, the
        cloning flag and the GPU-transform read are its, and the stage clone plan it consults is read there — so this
        calls it rather than restating it, and bounds the step of the renderer it built.

        The device's window is taken first and held until this context's first frame
        (:meth:`render`), because a context appearing on the device inside a peer's use of it is what corrupts it.
        """
        if self._context:
            return
        self._take_device()
        try:
            OVRTXRenderer.__init__(self, self.cfg)
        except BaseException:
            self._give_device()
            raise
        self._renderer = _BoundedStep(self._renderer, self.cfg.log_file_path, self._camera_names)
        self._context = True

    def _take_device(self) -> None:
        """Takes the device's one-at-a-time window, once for this renderer however often this is called."""
        if self._held:
            return
        _DEVICE.hold()
        self._held = True

    def _give_device(self) -> None:
        """Gives the device's window up, once, whatever this renderer has done with it since it took it."""
        if not self._held:
            return
        self._held = False
        _DEVICE.let_go()

    def _ensure_loaded(self) -> None:
        """Loads the one stage every camera's product lives in, whenever the cameras it draws have changed.

        Once per camera set in the ordinary case, which is what the first frame of a run costs: every camera has arrived
        by then, and its product is a prim in the stage that is loaded once. A camera that arrives after that changes
        the set, and one product list is one stage — so the stage is loaded again from a fresh context, with every
        camera bound to it again.
        """
        if self._loaded == frozenset(self._cameras) and not self._stage_dirty:
            return
        self._ensure_context()
        if self._loaded is not None:
            logger.info("Reloading the stage for %d cameras after a camera or appearance change", len(self._cameras))
            # The teardown and the rebuild are one appearance on the device, so the window is held across both: the
            # hold this renderer owns is given up by _release and taken again by _ensure_context, and this one covers
            # the moment between them, in which a peer's context would be built beside nothing.
            _DEVICE.hold()
            try:
                self._release()
                self._ensure_context()
            finally:
                _DEVICE.let_go()
        exported = self._export_stage()
        if not exported:
            return
        world = self._stage.GetPrimAtPath('/World') if self._stage is not None else None
        optical_depth = world.GetAttribute('osl:rtx:transmissionBounces') if world else None
        built_products = [_product(camera) for camera in self._cameras.values()]
        total_tiled_px = sum(p.tiled_width * p.tiled_height for p in built_products)
        for p in built_products:
            if min(p.tiled_width, p.tiled_height) < 300:
                logger.warning(
                    "OVRTX product %s tiled resolution (%dx%d) is below DLSS 300px floor; RTX will internally upscale.",
                    p.name, p.tiled_width, p.tiled_height,
                )
        if total_tiled_px > 6_000_000:
            logger.warning(
                "OVRTX total tiled canvas across %d cameras is %.2f MP (%s); high VRAM / descriptor pressure 鈥?"
                "consider lower width/height, fewer num_envs, or disabling visualization-only views.",
                len(built_products),
                total_tiled_px / 1e6,
                ", ".join(f"{p.name}:{p.tiled_width}x{p.tiled_height}" for p in built_products),
            )
        scope = _render_scope(built_products,
                              transmission_bounces=optical_depth.Get() if optical_depth else None)
        self._renderer.open_usd_from_string(exported + "\n\n" + scope)
        if getattr(self, "_use_ovrtx_cloning", False) and self._num_envs > 1:
            from isaaclab_ov.renderers.ovrtx_renderer import Semantic
            from pxr import UsdGeom
            self._clone_environments_in_ovrtx(self._num_envs)
            partition_tokens = [f"env_{i}" for i in range(self._num_envs)]
            env_prim_paths = [f"/World/envs/env_{i}" for i in range(self._num_envs)]
            self._renderer.write_attribute(
                env_prim_paths,
                "primvars:omni:scenePartition",
                partition_tokens,
                semantic=Semantic.TOKEN_STRING,
            )
            # Align each cloned env root's transform with its actual USD env_origin so static scenery & lights match!
            if self._stage is not None:
                xcache = UsdGeom.XformCache()
                mats = np.zeros((self._num_envs, 4, 4), dtype=np.float64)
                for i, ep in enumerate(env_prim_paths):
                    prim = self._stage.GetPrimAtPath(ep)
                    if prim.IsValid():
                        m = xcache.GetLocalToWorldTransform(prim)
                        mats[i] = np.array(m, dtype=np.float64)
                    else:
                        mats[i] = np.eye(4, dtype=np.float64)
                try:
                    self._renderer.write_attribute(
                        env_prim_paths,
                        "omni:xform",
                        mats,
                        semantic=Semantic.XFORM_MAT4x4,
                    )
                    self._renderer.write_attribute(
                        env_prim_paths,
                        "omni:resetXformStack",
                        np.full(self._num_envs, True, dtype=np.bool_),
                    )
                except Exception as e:
                    logger.warning("Failed to sync cloned env root transforms: %s", e)
            for camera in self._cameras.values():
                cam_paths = [f"/World/envs/env_{i}/{camera.rel_path}" for i in range(self._num_envs)]
                self._renderer.write_attribute(
                    cam_paths,
                    "omni:scenePartition",
                    partition_tokens,
                    semantic=Semantic.TOKEN_STRING,
                )
        self._initialized_scene = True
        self._bind_cameras()
        self._bind_objects()
        self._loaded = frozenset(self._cameras)
        self._stage_dirty = False
        self.update_transforms()


def install_ovrtx_backend() -> None:
    """Points upstream's renderer factory at :class:`MultiViewOVRTXRenderer` for the ``ovrtx`` name.

    **The factory, and not a call site.** ``isaaclab.renderers.renderer.Renderer`` is a ``FactoryBase``: it maps
    ``RendererCfg.renderer_type`` to :data:`BACKEND_KEY`, imports the backend's class out of ``isaaclab_<key>.renderers``
    the first time it builds one, and caches it — and the cache is consulted *before* that import, so registering here
    is what makes every ``ovrtx`` camera this class. ``FactoryBase.register`` is public and upstream's own extension
    point; the module the stock class lives in is left alone.

    Called from :func:`hardware.sensors.renderers.renderer_cfg_for`, where this tier builds the backend's config, which
    is before the first camera initialises and therefore before the factory's own registration could win. It is
    idempotent for this class and refuses a second class under the same key, which is upstream's rule and the reason
    the call site has to be this early.
    """
    from isaaclab.renderers import Renderer

    Renderer.register(BACKEND_KEY, MultiViewOVRTXRenderer)

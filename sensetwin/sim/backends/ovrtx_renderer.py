"""SenseTwin's lifecycle adapter for IsaacLab's native OVRTX renderer.

IsaacLab 3.0.0 owns one product, pose binding, and output buffer per camera. Its
``OVRTXRenderer.render_batch`` submits every registered product in one step.
This module keeps three properties SenseTwin needs around that contract:

* native context creation, stage load, first frame, and destruction are mutually
  exclusive across processes on the machine; the lock itself is
  :mod:`sensetwin.sim.backends.ovrtx_device`;
* a synchronous native step is bounded and reports a stall instead of waiting
  forever;
* the stage the scene was exported from stays observable, and the renderer
  counts its exports, so a scene rebuilt after a USD edit can be followed by the
  camera-side rebuild in :mod:`sensetwin.sensors.vision.stage_reload` and by
  deformable geometry that owns its own point bindings.

The renderer config selects this class directly.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from pxr import Usd, UsdGeom  # must precede the RTX runtime's USD plugin paths

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

from sensetwin.sim.backends.ovrtx_antialiasing import (
    camera_path_tracing_spp, dlaa_enabled, install_camera_dlaa, install_camera_path_tracing,
)
from sensetwin.sim.backends.ovrtx_device import (
    device_guard,
    hold_device,
    release_device,
)
from sensetwin.sim.backends.ovrtx_step import _BoundedStep, _StepStalled

__all__ = ["MultiViewOVRTXRenderer", "install_ovrtx_backend"]


def _guard_backend_close(backend: Any) -> None:
    """Wrap the native backend's idempotent ``close`` with the device guard."""
    if getattr(backend, "_sensetwin_close_guarded", False):
        return
    original_close = backend.close

    def guarded_close() -> None:
        with device_guard():
            original_close()

    backend.close = guarded_close
    backend._sensetwin_close_guarded = True


def _drop_scene_partitions(stage: Any, num_envs: int) -> None:
    """Remove the partition tokens a previous export authored.

    The upstream pass creates them with ``SdfJustCreatePrimAttributeInLayer``,
    which refuses a spec that already exists, so a second export of the same
    stage would fail before it exported anything. Dropping them first makes the
    pass idempotent; the same call authors them again for the new export.
    """
    with Usd.EditContext(stage, stage.GetRootLayer()):
        for index in range(num_envs):
            root = stage.GetPrimAtPath(f"/World/envs/env_{index}")
            if not root:
                continue
            _drop_environment_partitions(root)


def _drop_environment_partitions(root: Any) -> None:
    """Drop the environment and camera partition tokens below one root."""
    root.RemoveProperty("primvars:omni:scenePartition")
    for prim in Usd.PrimRange(root):
        if _is_camera_below(root, prim):
            prim.RemoveProperty("omni:scenePartition")


def _is_camera_below(root: Any, prim: Any) -> bool:
    """Whether a prim is a camera other than the environment root."""
    return prim.GetPath() != root.GetPath() and prim.IsA(UsdGeom.Camera)


class MultiViewOVRTXRenderer(OVRTXRenderer):
    """IsaacLab's native multi-view renderer plus lifecycle protections."""

    def __init__(self, cfg: Any) -> None:
        """Store the config without touching the RTX device yet."""
        self.cfg = cfg
        self._context_ready = False
        self._hold_depth = 0
        self._reload_depth = 0
        self._camera_names: dict[str, str] = {}
        self._stage: Any = None
        self._export_epoch = 0

    @property
    def stage(self) -> Any:
        """The live USD stage the loaded scene is exported from.

        Before the first export this is the session's current stage, which is
        exactly what the first export reads: a mesh authored now is part of it.
        """
        if self._stage is not None:
            return self._stage
        from isaaclab.sim.utils import get_current_stage

        return get_current_stage()

    @property
    def is_loaded(self) -> bool:
        """Whether the native scene holds an exported USD stage."""
        return bool(getattr(self, "_initialized_scene", False))

    @property
    def export_epoch(self) -> int:
        """How many stage exports this renderer has published [-].

        A binding belongs to one export; a reader compares this number with the
        one it bound at, to learn the scene under the binding was replaced.
        """
        return self._export_epoch

    @property
    def native(self) -> Any:
        """The native ovrtx renderer that per-frame bindings live on."""
        return self.backend.renderer

    def prepare_cameras(self, stage: Any, spec: Any) -> None:
        """Initialize the native context before this camera's own setup."""
        self._ensure_context()
        try:
            super().prepare_cameras(stage, spec)
        except BaseException:
            self._give_device()
            raise

    def prepare_stage(self, stage: Any, num_envs: int) -> None:
        """Initialize the context, export the shared stage, and count it."""
        self._ensure_context()
        try:
            self._export_stage(stage, num_envs)
        except BaseException:
            self._give_device()
            raise
        self._remember_export(stage)

    def _export_stage(self, stage: Any, num_envs: int) -> None:
        """Export one stage after making repeated exports idempotent."""
        if self._export_epoch:
            _drop_scene_partitions(stage, num_envs)
        super().prepare_stage(stage, num_envs)

    def _remember_export(self, stage: Any) -> None:
        """Publish the exported stage and its new epoch."""
        if stage is None:
            return
        self._stage = stage
        self._export_epoch += 1

    def create_render_data(self, spec: Any) -> Any:
        """Create native per-camera data and retain its camera name."""
        self._ensure_context()
        render_data = super().create_render_data(spec)
        source = (
            spec.camera_prim_paths[0]
            if spec.camera_prim_paths
            else "camera"
        )
        self._camera_names[render_data.render_product_path] = source
        return render_data

    def render_batch(self, render_data: Sequence[Any]) -> None:
        """Delegate one native batch and close creation's guard window."""
        if not render_data:
            return
        try:
            super().render_batch(render_data)
        except _StepStalled as error:
            raise RuntimeError(str(error)) from error
        finally:
            self._give_device()

    def render_products_batch(self, render_data: Sequence[Any]) -> set[str]:
        """Compatibility alias for the old internal batch method."""
        self.render_batch(render_data)
        return {data.render_product_path for data in render_data}

    @contextmanager
    def reload_scope(self) -> Iterator[None]:
        """Hold the RTX transition window across a scene rebuild.

        The window begins here and ends at the rebuilt renderer's next
        :meth:`render_batch`, as the first export's does: a reload is the
        same native transition as a creation, so a peer process must not run one
        beside it. A failure inside the block releases the window again, because
        no frame will come to release it.
        """
        outermost = getattr(self, "_reload_depth", 0) == 0
        if outermost:
            self._take_device()
        self._reload_depth = getattr(self, "_reload_depth", 0) + 1
        try:
            yield
        except BaseException:
            if outermost:
                while self._hold_depth > 0:
                    self._give_device()
            raise
        finally:
            self._reload_depth = max(0, getattr(self, "_reload_depth", 1) - 1)

    def cleanup(self, render_data: Any | None) -> None:
        """Release native resources and the matching diagnostic mapping."""
        product = getattr(render_data, "render_product_path", None)
        try:
            super().cleanup(render_data)
        finally:
            if product is not None:
                self._camera_names.pop(product, None)

    def close(self) -> None:
        """Release camera resources while holding the transition lock."""
        if not self._context_ready and not self._hold_depth:
            return
        saved_stage = getattr(getattr(self, "backend", None), "stage", None)
        saved_ordinal = getattr(self, "_current_ordinal", 0)
        self._take_device()
        try:
            if self._context_ready:
                super().close()
                if (
                    saved_stage is not None
                    and getattr(getattr(self, "backend", None), "stage", None) is saved_stage
                    and getattr(self, "_current_ordinal", 0) < saved_ordinal
                ):
                    self._current_ordinal = saved_ordinal
        finally:
            # A rebuild owns one hold through its first frame.
            keep = 1 if getattr(self, "_reload_depth", 0) > 0 else 0
            while self._hold_depth > keep:
                self._give_device()

    def _ensure_context(self) -> None:
        """Create the native backend once, under the RTX transition lock."""
        if self._context_ready:
            return
        self._take_device()
        try:
            OVRTXRenderer.__init__(self, self.cfg)
            if spp := camera_path_tracing_spp():
                install_camera_path_tracing(self, spp)
            elif dlaa_enabled():
                install_camera_dlaa(self)
            self.backend.renderer = _BoundedStep(
                self.backend.renderer,
                self.cfg.log_file_path,
                self._camera_names,
            )
            _guard_backend_close(self.backend)
        except BaseException:
            self._give_device()
            raise
        self._context_ready = True

    def _take_device(self) -> None:
        """Take a re-entrant hold on the RTX transition lock."""
        if self._hold_depth == 0:
            hold_device()
        self._hold_depth += 1

    def _give_device(self) -> None:
        """Release this renderer's current transition hold, if it has one."""
        if self._hold_depth == 0:
            return
        self._hold_depth -= 1
        if self._hold_depth == 0:
            release_device()


def install_ovrtx_backend(cfg: Any) -> Any:
    """Point an OVRTX renderer config at this lifecycle adapter."""
    cfg.class_type = MultiViewOVRTXRenderer
    return cfg

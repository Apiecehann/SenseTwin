"""Guard native OVRTX lifecycle and coordinate synchronous preview batches."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np
from pxr import Usd, UsdGeom  # must precede the RTX runtime's USD plugin paths

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer

from sensetwin.sim.backends.ovrtx_antialiasing import (
    dlaa_enabled,
    install_camera_dlaa,
)
from sensetwin.sim.backends.ovrtx_device import (
    device_guard,
    hold_device,
    release_device,
)
from sensetwin.sim.backends.ovrtx_observer import _Preview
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
    """Drop partition tokens because re-export rejects existing specs."""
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

    _preview: _Preview | None = None
    _attached_stage: Any = None

    @contextmanager
    def preview_capture(
        self,
        attach: Callable[[], Mapping[str, str]],
        render_cfg: Any,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Join observer products to the next camera batch in this read."""
        if self._preview is not None:
            raise RuntimeError("a preview capture is already active")
        request = _Preview(attach, render_cfg)
        self._preview = request
        try:
            yield request.frames
            if not request.frames:
                raise RuntimeError("preview received no sensor batch")
        finally:
            self._preview = None

    def _preview_batch(self) -> Any:
        request = self._preview
        if request is None or request.frames:
            return nullcontext()
        return request.batch(self)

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
        """Return the live source stage, even before the first export."""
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
        # IsaacLab marks the scene initialized before attachment succeeds.
        self._attached_stage = getattr(self.backend, "stage", None)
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
            with self._preview_batch():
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
        """Hold the device through the rebuilt scene's first frame."""
        outermost = self._begin_reload()
        try:
            yield
        except BaseException:
            if outermost:
                self._release_to(0)
            raise
        finally:
            self._reload_depth = max(0, getattr(self, "_reload_depth", 1) - 1)

    def _begin_reload(self) -> bool:
        depth = getattr(self, "_reload_depth", 0)
        if not depth:
            self._take_device()
        self._reload_depth = depth + 1
        return depth == 0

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
        self._take_device()
        try:
            if self._context_ready:
                self._close_scene()
        finally:
            # A rebuild owns one hold through its first frame.
            self._release_to(int(getattr(self, "_reload_depth", 0) > 0))

    def _close_scene(self) -> None:
        """Keep ordinal progression when close retains the native stage."""
        stage = getattr(getattr(self, "backend", None), "stage", None)
        ordinal = getattr(self, "_current_ordinal", 0)
        super().close()
        backend = getattr(self, "backend", None)
        if stage is None or getattr(backend, "stage", None) is not stage:
            return
        self._resume_stage(stage, ordinal)

    def _resume_stage(self, stage: Any, ordinal: int) -> None:
        self._current_ordinal = max(self._current_ordinal, ordinal)
        if self._reload_depth and self._attached_stage is stage:
            self.native.detach_ovstage()
            self._attached_stage = None

    def _release_to(self, depth: int) -> None:
        while self._hold_depth > depth:
            self._give_device()

    def _ensure_context(self) -> None:
        """Create the native backend once, under the RTX transition lock."""
        if self._context_ready:
            return
        self._take_device()
        try:
            self._initialize_backend()
        except BaseException:
            self._give_device()
            raise
        self._context_ready = True

    def _initialize_backend(self) -> None:
        OVRTXRenderer.__init__(self, self.cfg)
        if dlaa_enabled():
            install_camera_dlaa(self)
        self.backend.renderer = _BoundedStep(
            self.backend.renderer,
            self.cfg.log_file_path,
            self._camera_names,
        )
        _guard_backend_close(self.backend)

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

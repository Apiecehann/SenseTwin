"""The per-camera half of the RTX backend: what one camera's calls are routed by.

One RTX context is handed to every camera whose config compares equal, so the class that answers for it is the one
in :mod:`deps.ovrtx_renderer`; this mixin is the part of that class which routes a call to the camera it is about -
a render product, a binding and a pose per camera - and gives the context up again, while the creation, the stage
load and the device's window over them are the face module's.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pxr.Usd  # noqa: F401  # before the RTX runtime, and that is the point (deps/ovrtx_renderer.py states why)

import numpy as np
import warp as wp

from sensetwin.sim.backends.ovrtx_lifetime import destroy_renderer
from sensetwin.sim.backends.ovrtx_stage import ENV_0_PREFIX, _CameraRenderData, _camera_key, _product_path
from sensetwin.sim.backends.ovrtx_step import _StepStalled
from isaaclab_ov.renderers.ovrtx_renderer import (
    OVRTXCameraRenderData,
    PrimMode,
    Semantic,
)

logger = logging.getLogger(__name__)


class _MultiViewContext:
    """Routes one camera's calls: its render data, its binding, its outputs, its pose and its frame.

    Mixed into :class:`~deps.ovrtx_renderer.MultiViewOVRTXRenderer` ahead of the vendored
    :class:`isaaclab_ov.renderers.ovrtx_renderer.OVRTXRenderer`, so every ``super()`` call here reaches the vendored
    method it did before the split. That is why the teardown is here and not beside the creation: ``_release``'s own
    ``super().cleanup(None)`` has to skip this class's per-camera ``cleanup`` and reach the vendored one.
    """

    def __init__(self, cfg: Any) -> None:
        """Starts with no runtime: the context belongs to the cameras, and no camera has arrived yet.

        The vendored constructor is what turns a config into an ``ovrtx.Renderer``, and it is called at the first camera
        rather than here: the tier builds a backend before any scene exists, and that constructor initialises the RTX
        runtime — a GPU, a shader cache — which is not something to do for a class a caller may only be inspecting.

        Args:
            cfg: The backend's config, carried whole into the context — the log file included, so the products of one
                run share it.
        """
        self.cfg = cfg
        self._stage: Any = None
        self._num_envs: int = 0
        self._cameras: dict[tuple[str, ...], _CameraRenderData] = {}
        self._camera_names: dict[str, str] = {}
        self._loaded: frozenset[tuple[str, ...]] | None = None
        self._context: bool = False
        self._held: bool = False
        self._stage_dirty: bool = False

    def invalidate_stage(self) -> None:
        """Reload material/light edits before the next frame (docs/04-hardware §10)."""
        self._stage_dirty = True

    def prepare_cameras(self, stage: Any, spec: Any) -> None:
        """Builds the context on the first camera, and hands this camera's own stage setup to the vendored backend.

        Nothing is exported here. One context loads one stage for every camera, so the export waits for the frame that
        first needs it — which is what lets a camera built later still carry the stage attributes its own
        ``prepare_cameras`` wrote (see :meth:`prepare_stage`).
        """
        self._ensure_context()
        super().prepare_cameras(stage, spec)

    def prepare_stage(self, stage: Any, num_envs: int) -> None:
        """Remembers the stage and the environment count, because the one export is written from both.

        Upstream prepares one renderer's stage once and the vendored backend consumes it there and then. Here the export
        has to wait for every camera that will be in it: each camera states its own overrides in ``prepare_cameras``, and
        one product list is one stage, so a stage exported at the first camera would not be the stage the last camera
        asked for. A different stage invalidates what was loaded from the previous one.
        """
        if stage is not self._stage:
            self._loaded = None
        self._stage = stage
        self._num_envs = num_envs

    def create_render_data(self, spec: Any) -> _CameraRenderData:
        """Records a camera, and the render product the one context will draw it through.

        No stage is loaded and no product exists yet: a product is a prim in the one stage, so this only says which
        camera has arrived and what its product will be called. The load happens at the first call that needs the
        context, and every camera that arrived by then is in it.

        Raises:
            RuntimeError: If the camera does not sit under the environment root, which is where ``ovrtx`` clones from.
        """
        key = _camera_key(spec)
        first = key[0]
        if not first.startswith(ENV_0_PREFIX):
            raise RuntimeError(f"Expected camera prim under '{ENV_0_PREFIX}', got '{first}'")
        render_data = _CameraRenderData(
            key=key,
            rel_path=spec.camera_path_relative_to_env_0,
            product=_product_path(spec.camera_path_relative_to_env_0, tuple(self._camera_names)),
            spec=spec,
            data=OVRTXCameraRenderData(
                spec,
                spec.device,
                render_scope_name=f"RenderCamera_{len(self._cameras)}",
            ),
        )
        self._cameras[key] = render_data
        self._camera_names[render_data.product] = first
        self._device = spec.device
        return render_data

    def set_outputs(self, render_data: _CameraRenderData, output_data: dict[str, Any]) -> None:
        """Registers this camera's output buffers with this camera's render data, which is where a frame is written."""
        super().set_outputs(render_data.data, output_data)

    def update_transforms(self) -> None:
        """Syncs the one scene's dynamic bodies, once per physics step, for every camera in it.

        The context calls this at most once per step and the vendored method writes every body the context bound, so
        with one context this is the vendored call. It is guarded because the context may ask before its first camera
        has built it — the renderers upstream holds exist as soon as a camera names them.
        """
        if not self._context:
            return
        super().update_transforms()

    def update_camera(self, render_data: _CameraRenderData, positions: Any, orientations: Any, intrinsics: Any) -> None:
        """Writes this camera's pose into this camera's own binding, and no other's."""
        self._ensure_loaded()
        with self._as_camera(render_data):
            super().update_camera(render_data.data, positions, orientations, intrinsics)

    def render(self, render_data: _CameraRenderData) -> None:
        """Steps this camera's own render product, which produces this camera's frame.

        A step that has stopped is raised here rather than logged by the vendored ``render``'s own ``except Exception``,
        because a render that no longer returns must not be answered with the frame before it.

        This call is where the window the context was created in ends, whatever it answers: the runtime's device is the
        box's, what it may not have is a context appearing or disappearing inside its use, and a context whose first
        frame has been attempted has stopped appearing (the module docstring measures the window).
        """
        try:
            self._ensure_loaded()
            with self._as_camera(render_data):
                super().render(render_data.data)
        except _StepStalled as stalled:
            raise RuntimeError(str(stalled)) from None
        finally:
            self._give_device()

    def render_products_batch(self, render_datas: list[_CameraRenderData]) -> set[str]:
        """Step multiple cameras' RenderProducts in ONE single `ovrtx.step()` call.

        Returns the set of `rd.product` paths that actually produced a fresh frame so callers
        never commit stale buffers or clear `_is_outdated` for a camera whose product was absent.
        """
        rendered: set[str] = set()
        if not render_datas:
            return rendered
        products = None
        try:
            self._ensure_loaded()
            if self._renderer is None:
                return rendered
            product_set = {rd.product for rd in render_datas}
            products = self._renderer.step(
                render_products=product_set,
                delta_time=1.0 / 60.0,
            )
            for rd in render_datas:
                if rd.product in products and len(products[rd.product].frames) > 0:
                    self._process_render_frame(
                        rd.data,
                        products[rd.product].frames[0],
                        rd.data.warp_buffers,
                    )
                    if rd.data.ppisp_pipeline is not None:
                        rd.data.ppisp_pipeline.apply(
                            rd.data.warp_buffers["rgb_hdr"],
                            rd.data.warp_buffers["rgba"],
                        )
                    rendered.add(rd.product)
                else:
                    logger.warning(
                        "OVRTX batch render did not return a frame for product %s; leaving camera outdated",
                        rd.product,
                    )
            return rendered
        except _StepStalled as stalled:
            raise RuntimeError(str(stalled)) from None
        finally:
            if products is not None:
                destroy_fn = getattr(products, "_destroy_fn", None)
                if callable(destroy_fn):
                    try:
                        destroy_fn()
                    except Exception:
                        pass
                    try:
                        products._destroy_fn = lambda: None
                    except Exception:
                        pass
                del products
            self._give_device()

    def cleanup(self, render_data: _CameraRenderData | None) -> None:
        """Releases the camera this data belongs to, and the context when it was the last one.

        ``None`` is a camera that never reached render data — upstream's ``Camera`` passes its own field, which is
        ``None`` until it initialises — and there is nothing of this backend's to release for one. Upstream's
        ``cleanup`` releases the whole renderer whatever it is handed, so with one context between two cameras the first
        camera to be destroyed would take the other's picture with it; here a camera releases its own binding, and the
        context goes when no camera is left to draw. A camera that leaves leaves its product prim in the stage, which is
        harmless — nothing steps it again — but the loaded stage no longer has a product for it.
        """
        if render_data is None:
            return
        camera = self._cameras.pop(render_data.key, None)
        if camera is None:
            return
        self._unbind(camera.binding)
        self._camera_names.pop(camera.product, None)
        if self._loaded is not None:
            self._loaded = self._loaded - {camera.key}
        if not self._cameras:
            self._release()

    def _export_stage(self) -> str:
        """Exports the stage by the vendored preparation, at the moment this context loads it, and returns the string.

        ``OVRTXRenderer.prepare_stage`` is what authors the scene-partition attributes and exports the stage into the
        string its own renderer loads. Called here rather than when upstream calls it, so that the export contains every
        camera's own stage setup — and again when a camera arrives after a load, which is the same export by design: the
        stage the runtime holds is one stage.
        """
        super().prepare_stage(self._stage, self._num_envs)
        exported = self._exported_usd_string or ""
        self._exported_usd_string = None
        return exported

    def _bind_cameras(self) -> None:
        """Gives every camera its own binding on its own prims, and says the camera does not inherit its parent's xform.

        One binding per camera, because one binding is one camera's pose: the vendored backend binds the camera its
        instance was initialised from, and this context draws every camera it was given.
        """
        for camera in self._cameras.values():
            prim_paths = [f"/World/envs/env_{index}/{camera.rel_path}" for index in range(camera.spec.num_instances)]
            camera.binding = self._renderer.bind_attribute(
                prim_paths=prim_paths,
                attribute_name="omni:xform",
                semantic=Semantic.XFORM_MAT4x4,
                prim_mode=PrimMode.EXISTING_ONLY,
            )
            try:
                self._renderer.write_attribute(
                    prim_paths=prim_paths,
                    attribute_name="omni:resetXformStack",
                    tensor=np.full(len(prim_paths), True, dtype=np.bool_),
                )
            except Exception as e:  # noqa: BLE001  # the vendored backend warns rather than stops for this one
                logger.warning("Failed to write omni:resetXformStack: %s", e)

    def _bind_objects(self) -> None:
        """Binds the dynamic bodies once for the whole context, so one transform sync reaches every camera's picture.

        The vendored backend filters the one camera its instance was built for out of the bodies it syncs; this context
        draws every camera, so the filter is every camera's path. Binding once is what one scene means: two cameras see
        the same bodies and there is one write per step (``docs/01-dependencies`` §3).
        """
        try:
            from isaaclab_newton.physics import NewtonManager
        except ImportError:
            logger.info("Newton not available, skipping object bindings")
            return
        try:
            model = NewtonManager.get_model()
            labels = getattr(model, "body_label", None) if model is not None else None
            if not labels:
                logger.info("Newton model has no body_label, skipping object bindings")
                return

            rel_paths = tuple(camera.rel_path for camera in self._cameras.values())
            object_paths: list[str] = []
            newton_indices: list[int] = []
            for index, path in enumerate(labels):
                if "/World/envs/" not in path or "GroundPlane" in path or any(rel in path for rel in rel_paths):
                    continue
                object_paths.append(path)
                newton_indices.append(index)
            if not object_paths:
                logger.info("No dynamic objects found for binding")
                return

            self._object_binding = self._renderer.bind_attribute(
                prim_paths=object_paths,
                attribute_name="omni:xform",
                semantic=Semantic.XFORM_MAT4x4,
                prim_mode=PrimMode.EXISTING_ONLY,
            )
            try:
                self._renderer.write_attribute(
                    prim_paths=object_paths,
                    attribute_name="omni:resetXformStack",
                    tensor=np.full(len(object_paths), True, dtype=np.bool_),
                )
            except Exception as e:  # noqa: BLE001  # the vendored backend warns rather than stops for this one
                logger.warning("Failed to write omni:resetXformStack on objects: %s", e)

            if self._object_binding is not None:
                self._object_newton_indices = wp.array(newton_indices, dtype=wp.int32, device=self._device)
            else:
                logger.warning("Object binding is None")
        except Exception as e:  # noqa: BLE001  # a scene that cannot sync bodies still renders, as the vendored one does
            logger.warning("Error setting up object bindings: %s", e)

    def _release(self) -> None:
        """Gives up the context: every binding, the runtime's own handle, and what the loaded stage was loaded with.

        The device's window is taken for the teardown even when this context never reached a frame, because the call that
        destroys a context is the same one the runtime faults in when a peer is creating or destroying another: measured,
        an unguarded pair of cycling processes lost 2 of its 6 processes to a heap corruption named ``shutdownRTX``, and
        the same pair finished 6 of 6 with the window taken here (the module docstring states both).
        """
        self._take_device()
        try:
            for camera in self._cameras.values():
                self._unbind(camera.binding)
                camera.binding = None
            self._unbind(self._object_binding)
            self._object_binding = None
            self._object_newton_indices = None
            renderer = getattr(self, "_renderer", None)
            try:
                super().cleanup(None)
            finally:
                if renderer is not None:
                    destroy_renderer(renderer)
            self._context = False
            self._loaded = None
        finally:
            self._give_device()

    def _unbind(self, binding: Any) -> None:
        """Releases one binding, saying so rather than raising if the runtime has already destroyed it."""
        if binding is None:
            return
        try:
            binding.unbind()
        except Exception as e:  # noqa: BLE001  # teardown of a dead runtime is not an error here
            if "destroyed" not in str(e).lower():
                logger.warning("Error unbinding a camera binding: %s", e)

    @contextmanager
    def _as_camera(self, camera: _CameraRenderData) -> Iterator[None]:
        """Puts one camera's own state where the vendored methods read it, for the length of one call.

        The vendored backend is written for one camera per instance: ``update_camera`` writes into
        ``self._camera_binding`` and ``render`` steps ``self._render_product_paths``. This context keeps one binding and
        one product per camera, so a call about one camera moves that camera's in and the previous one back out — which
        is what keeps the frame path (the step, the tile extraction, the ISP) the vendored code's own.
        """
        previous = (self._camera_binding, self._render_product_paths)
        self._camera_binding = camera.binding
        self._render_product_paths = [camera.product]
        try:
            yield
        finally:
            self._camera_binding, self._render_product_paths = previous

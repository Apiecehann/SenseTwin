"""Build the observer RenderProducts a Bench preview reads.

The observer channel is one product per camera on the environment's existing
OVRTX renderer. The products are a reference layer added through the native
renderer's public API after the scene's stage is loaded, so they share that
renderer, its stage, its object poses and its camera bindings. This is not a
second renderer and no third-party product builder is changed.

The layer is built before the first render from the camera prims the scene
already authored, and attached once the native renderer has loaded the stage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from sensetwin.sim.backends.ovrtx_antialiasing import apply_dlaa, dlaa_enabled
from sensetwin.sensors.vision.camera import camera_entity_name

__all__ = [
    "OBSERVER_SCOPE",
    "ObserverProducts",
    "attach_observer_products",
    "observer_product_paths",
    "observer_products",
    "resolve_camera_prim_path",
]

OBSERVER_SCOPE: str = "/SenseTwinObserver"
"""The reference root every observer product lives under [-]."""

OBSERVER_VAR: str = f"{OBSERVER_SCOPE}/Vars/LdrColor"
"""The shared LDR render variable the observer products read [-]."""

_API_SCHEMAS: tuple[str, ...] = (
    "OmniRtxSettingsCommonAdvancedAPI_1",
    "OmniRtxSettingsPtAPI_1",
    "OmniRtxSettingsPtAdvancedAPI_1",
)
"""The RTX schemas an observer product applies to itself [-]."""


@dataclass(frozen=True, slots=True)
class ObserverProducts:
    """The observer reference layer, its product paths, and its cameras.

    Attributes:
        usd: The reference layer as a USDA string.
        paths: View name to product path.
        cameras: View name to the camera prim path the product draws through.
    """

    usd: str
    paths: dict[str, str]
    cameras: dict[str, str]

    def describe(self) -> dict[str, str]:
        """Returns the product paths a preview records."""
        return dict(self.paths)


def observer_product_paths(views: Sequence[str]) -> dict[str, str]:
    """Returns one observer product path per camera view, keyed by view name.

    Args:
        views: Camera view names, in panel order.

    Returns:
        A mapping from a view's name to its observer product path.
    """
    return {
        str(view): f"{OBSERVER_SCOPE}/{_prim_name(str(view))}"
        for view in views
    }


def observer_products(env: Any, render_cfg: Any) -> ObserverProducts:
    """Builds the observer reference layer for a built Bench environment.

    The camera prim paths are resolved from the live stage, but the layer is
    not written into it: it is handed to :func:`attach_observer_products` after
    the native renderer has loaded the scene, which is where the renderer's
    product registry accepts it.

    Args:
        env: The built Bench environment.
        render_cfg: The benchmark render statement.

    Returns:
        The reference layer, product paths and camera paths.

    Raises:
        ValueError: If the environment carries no camera view, or a camera
            prim path cannot be resolved.
    """
    from isaaclab.sim.utils import get_current_stage

    views = tuple(str(view) for view in (env.cfg.sensors.views or ()))
    if not views:
        raise ValueError("the observer channel needs at least one camera view")
    stage = get_current_stage()
    paths = observer_product_paths(views)
    cameras = {
        view: resolve_camera_prim_path(
            stage,
            env.scene[camera_entity_name(view)],
        )
        for view in views
    }
    return ObserverProducts(
        usd=_build_layer(paths, cameras, render_cfg),
        paths=paths,
        cameras=cameras,
    )


def attach_observer_products(
    renderer: Any,
    products: ObserverProducts,
) -> None:
    """Adds the observer reference to a loaded native renderer.

    The camera relationship is written after the reference is added, because a
    cross-reference relationship is not the binding the renderer's fabric reads
    on its own. This is the same public write the dataset product uses for its
    own camera.

    Args:
        renderer: The environment's OVRTX lifecycle adapter.
        products: The observer layer and its camera paths.
    """
    if getattr(renderer, "_use_ovstage", False):
        renderer._sensetwin_observer_reference = _attach_ovstage(renderer, products)
        return
    native = renderer.native
    reference = native.add_usd_reference_from_string(
        products.usd,
        OBSERVER_SCOPE,
    )
    for view, product_path in products.paths.items():
        native.write_array_attribute(
            prim_paths=[product_path],
            attribute_name="camera",
            tensors=[[products.cameras[view]]],
        )
    renderer._sensetwin_observer_reference = reference


def _attach_ovstage(renderer: Any, products: ObserverProducts) -> int:
    """Publish the reference and restore its external camera targets in Fabric."""
    import ovstage

    stage = renderer.backend.stage
    paths = renderer.backend.paths
    ordinal = renderer._current_ordinal
    reference = ovstage.population.add_usd_reference_from_string(
        stage, products.usd, OBSERVER_SCOPE
    )
    try:
        ovstage.population.apply_usd_changes(stage, ordinal=ordinal)
        for view, product in products.paths.items():
            path_list = paths.create_path_list_from_strings([product])
            try:
                with stage.query_from_path_list(path_list) as query:
                    target = paths.intern_path(products.cameras[view])
                    stage.write_attribute(
                        query, "camera", ordinal=ordinal,
                        tensors=np.array([target], dtype=np.uint64),
                        is_array=True,
                        semantic=ovstage.AttributeSemantic.RELATIONSHIP_PATH_ID,
                    ).wait()
            finally:
                paths.destroy_path_list(path_list)
    except BaseException:
        renderer._remove_camera_reference(reference)
        raise
    return reference


def resolve_camera_prim_path(stage: Any, camera: Any) -> str:
    """Returns the live-stage path of a built camera sensor.

    The sensor's configured prim path may still carry the environment regex,
    because a task states a mount before a world exists. The live stage is what
    answers which prim the observer product must target, so the path is checked
    against the stage and resolved from the environment root when needed.

    Args:
        stage: The live USD stage.
        camera: A built camera sensor.

    Returns:
        The camera prim path.

    Raises:
        ValueError: If the configured path is absent and no camera with that
            entity name exists under environment zero.
    """
    stated = str(getattr(camera.cfg, "prim_path", ""))
    expanded = stated.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
    if expanded and Sdf.Path.IsValidPathString(expanded) and stage.GetPrimAtPath(expanded).IsValid():
        return expanded
    expected = expanded.rsplit("/", 1)[-1] if expanded else ""
    root = stage.GetPrimAtPath("/World/envs/env_0")
    if root.IsValid():
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Camera) and (
                not expected or prim.GetName() == expected
            ):
                return str(prim.GetPath())
    raise ValueError(
        f"observer camera {expected or stated!r} is not in the live stage; "
        "the observer product needs the camera prim the scene built"
    )


def _build_layer(
    paths: Mapping[str, str],
    cameras: Mapping[str, str],
    render_cfg: Any,
) -> str:
    """Returns the observer reference layer as a USDA string."""
    stage = Usd.Stage.CreateInMemory()
    scope = UsdGeom.Scope.Define(stage, OBSERVER_SCOPE)
    stage.SetDefaultPrim(scope.GetPrim())
    UsdGeom.Scope.Define(stage, f"{OBSERVER_SCOPE}/Vars")
    var = stage.DefinePrim(OBSERVER_VAR, "RenderVar")
    var.CreateAttribute(
        "sourceName", Sdf.ValueTypeNames.String
    ).Set("LdrColor")
    for view, product_path in paths.items():
        _define_product(
            stage,
            product_path,
            cameras[view],
            render_cfg,
        )
    return stage.GetRootLayer().ExportToString()


def _prim_name(view: str) -> str:
    """Returns a USD-safe prim name for one view name."""
    cleaned = "".join(
        char if char.isalnum() or char == "_" else "_" for char in view
    )
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"view_{cleaned}" if cleaned else "view"
    return cleaned


def _define_product(
    stage: Any,
    product_path: str,
    camera_path: str,
    render_cfg: Any,
) -> None:
    """Defines one observer RenderProduct from the render statement."""
    width, height = render_cfg.observer_resolution()
    product = stage.DefinePrim(product_path, "RenderProduct")
    product.SetMetadata(
        "apiSchemas",
        Sdf.TokenListOp.Create(prependedItems=list(_API_SCHEMAS)),
    )
    product.CreateRelationship("camera").SetTargets([camera_path])
    product.CreateRelationship("orderedVars").SetTargets([OBSERVER_VAR])
    product.CreateAttribute(
        "resolution", Sdf.ValueTypeNames.Int2
    ).Set(Gf.Vec2i(int(width), int(height)))
    if render_cfg.render_mode == "RealTimePathTracing" and dlaa_enabled():
        apply_dlaa(product)
    for name, kind, value in _settings(render_cfg):
        product.CreateAttribute(name, kind).Set(value)


def _settings(render_cfg: Any) -> tuple[tuple[str, Any, Any], ...]:
    """Returns the RTX settings one observer product authors.

    A bounce limit is deliberately absent: the OVRTX default stands, which is
    the statement the benchmark's observer channel keeps.
    """
    spp = int(render_cfg.spp)
    iteration = min(int(render_cfg.samples_per_iteration), spp)
    return (
        (
            "omni:rtx:rendermode",
            Sdf.ValueTypeNames.Token,
            str(render_cfg.render_mode),
        ),
        ("omni:rtx:pt:samplesPerPixel", Sdf.ValueTypeNames.UInt, spp),
        ("omni:rtx:pt:samplesPerIteration", Sdf.ValueTypeNames.Int, iteration),
        (
            "omni:rtx:pt:denoising:enabled",
            Sdf.ValueTypeNames.Bool,
            bool(render_cfg.denoise),
        ),
        (
            "omni:rtx:pt:denoising:optix:temporal",
            Sdf.ValueTypeNames.Bool,
            False,
        ),
        (
            "omni:rtx:pt:temporalAccumulation",
            Sdf.ValueTypeNames.Bool,
            False,
        ),
        (
            "omni:rtx:autoExposure:enabled",
            Sdf.ValueTypeNames.Bool,
            False,
        ),
        (
            "omni:rtx:rt:ecoMode:enabled",
            Sdf.ValueTypeNames.Bool,
            False,
        ),
        (
            "omni:rtx:background:source:type",
            Sdf.ValueTypeNames.Token,
            "domeLight",
        ),
        (
            "omni:rtx:rt:ambientLight:intensity",
            Sdf.ValueTypeNames.Float,
            1.0,
        ),
        (
            "omni:rtx:waitForEvents",
            Sdf.ValueTypeNames.TokenArray,
            ["AllLoadingFinished", "OnlyOnFirstRequest"],
        ),
    )

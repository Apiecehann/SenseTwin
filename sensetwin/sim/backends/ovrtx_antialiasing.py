"""Optional native-resolution DLAA settings for real-time RTX products."""
from __future__ import annotations

import os
from types import FunctionType, MethodType

from pxr import Sdf, Usd


def dlaa_enabled() -> bool:
    return os.environ.get("SENSETWIN_OVRTX_RTXAA") == "1"


def apply_dlaa(product) -> None:
    product.AddAppliedSchema("OmniRtxSettingsRtAPI_1")
    for name, kind, value in (
        ("omni:rtx:post:dlss:execMode", Sdf.ValueTypeNames.Token, "rtxaa"),
        ("omni:rtx:post:aa:op", Sdf.ValueTypeNames.Token, "rtxaa"),
        ("omni:rtx:post:dlss:manualScaling", Sdf.ValueTypeNames.Float, 1.0),
    ):
        product.CreateAttribute(name, kind).Set(value)


def install_camera_dlaa(renderer) -> None:
    """Decorate this renderer's camera product at registration, before native loading.

    The pinned Isaac Lab exposes a USD product builder but no per-renderer hook.
    Bind the three registration paths to a private builder namespace so other
    renderer instances retain their native behavior.
    """
    from isaaclab_ov.renderers import ovrtx_renderer as upstream

    def build_product(spec, data, **kwargs):
        usd = upstream.build_render_product_as_string(spec, data, **kwargs)
        if any(str(kind).startswith("simple_shading") for kind in (spec.cfg.data_types or ())):
            return usd
        layer = Sdf.Layer.CreateAnonymous()
        layer.ImportFromString(usd)
        stage = Usd.Stage.Open(layer)
        apply_dlaa(stage.GetPrimAtPath(data.render_product_path))
        return layer.ExportToString()

    namespace = dict(vars(upstream), build_render_product_as_string=build_product)
    for name in (
        "_initialize_camera_render_data_from_spec_legacy",
        "_initialize_camera_render_data_from_spec_ovstage",
        "_register_camera",
    ):
        original = getattr(upstream.OVRTXRenderer, name)
        method = FunctionType(original.__code__, namespace, name, original.__defaults__, original.__closure__)
        method.__kwdefaults__ = original.__kwdefaults__
        setattr(renderer, name, MethodType(method, renderer))

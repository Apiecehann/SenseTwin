"""The render scope: one product per camera, and one product's scope is the vendored builder's own string.

Split out of ``test_ovrtx_backend.py``, which keeps the backend's own declarations. What one product is named, what
its cameras and its frame are, and the drift guard that holds its scope text byte for byte against the builder's.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("pxr.Usd")  # first: the runtime publishes its own USD plugin paths (docs/01-dependencies §4)
pytest.importorskip("ovrtx")
pytest.importorskip("isaaclab_ov")

from deps import ovrtx_renderer  # noqa: E402
from isaaclab_ov.renderers.ovrtx_usd import (  # noqa: E402
    _tiled_resolution,
    build_render_scope_usd,
    get_render_var_configs,
)

from _ovrtx_scene import (
    ENV_COUNT,
    SCENE_PRIM,
    SCENE_REL,
    WRIST_PRIM,
    WRIST_PRODUCT,
    WRIST_REL,
    _spec,
)


# The render scope: one product per camera, and one product's scope is the vendored builder's own string.


def _product(name: str, cameras: tuple[str, ...], width: int, height: int, data_types: tuple[str, ...] = ("rgb",)) -> Any:
    """One render product as the module computes it, but stated here so a test can choose the inputs."""
    return ovrtx_renderer._Product(
        name=name,
        camera_paths=cameras,
        tiled_width=width,
        tiled_height=height,
        minimal_mode=ovrtx_renderer._resolve_rtx_minimal_mode(list(data_types)),
        render_vars=tuple(get_render_var_configs(list(data_types))),
    )


@pytest.mark.parametrize("data_types", [("rgb",), ("simple_shading_full_mdl",)])
def test_one_products_scope_is_the_vendored_builders_own_string(data_types: tuple[str, ...]) -> None:
    """The drift guard: every setting in a product is the vendored builder's text, not a copy of it that can rot.

    One product's scope is what that builder returns, byte for byte — so a setting upstream adds to a render product
    (the api schema, the ambient intensity, the render mode, the events a frame waits for) is in this module's text the
    day it is in theirs, and a setting they change breaks this test rather than a render. The second case is a
    *minimal-mode* product, which is the branch that writes ``omni:rtx:minimal:mode`` instead of path tracing.
    """
    product = _product(
        "RenderProduct",
        ("/World/envs/env_0/Camera_scene", "/World/envs/env_1/Camera_scene"),
        960,
        270,
        data_types,
    )
    assert ovrtx_renderer._render_scope([product]) == build_render_scope_usd(
        camera_paths=list(product.camera_paths),
        render_product_name=product.name,
        render_var_path=product.render_vars[0][0],
        render_var_name=product.render_vars[0][1],
        source_name=product.render_vars[0][2],
        tiled_width=product.tiled_width,
        tiled_height=product.tiled_height,
        minimal_mode=product.minimal_mode,
        render_var_configs=list(product.render_vars),
    )


def test_glass_depth_applies_to_each_path_traced_product_only() -> None:
    from pxr import Usd
    products = [_product('Scene', (SCENE_PRIM,), 64, 48),
                _product('Wrist', (WRIST_PRIM,), 64, 48),
                _product('Minimal', (SCENE_PRIM,), 64, 48, ('simple_shading_full_mdl',))]
    text = ovrtx_renderer._render_scope(products, transmission_bounces=12)
    stage = Usd.Stage.CreateInMemory()
    assert stage.GetRootLayer().ImportFromString('#usda 1.0\n' + text)
    key = 'omni:rtx:rtpt:maxSpecularAndTransmissionBounces'
    for name in ('Scene', 'Wrist'):
        assert stage.GetPrimAtPath('/Render/' + name).GetAttribute(key).Get() == 12
    assert not stage.GetPrimAtPath('/Render/Minimal').GetAttribute(key)
    assert 'maxBounces' not in text  # Diffuse lighting keeps its original depth.


@pytest.mark.parametrize('value', [0, -1, 1.5, True])
def test_invalid_glass_depth_is_rejected(value):
    with pytest.raises(ValueError, match='positive integer'):
        ovrtx_renderer._render_scope([], transmission_bounces=value)


def test_two_cameras_are_two_products_in_one_scope() -> None:
    """One scope, however many cameras: the runtime refuses a file that declares the scope twice.

    Concatenating the vendored builder's output once per camera is the obvious way to put two products in one stage and
    the runtime will not load it — measured, ``open_usd`` answers "Duplicate prim 'Render' at '\\"Render\\"' in
    </Render>". So the products are written into one scope here, and the render var they share is stated once.
    """
    scope = ovrtx_renderer._render_scope(
        [
            _product("Camera_wrist", (f"/World/envs/env_0/{WRIST_REL}",), 64, 48),
            _product("Camera_scene", (f"/World/envs/env_0/{SCENE_REL}",), 480, 270),
        ]
    )
    assert scope.count('def Scope "Render"') == 1, "two scope blocks is a file the runtime refuses"
    assert scope.count("def RenderProduct") == 2
    assert scope.count('def RenderVar "LdrColor"') == 1, "the var the two products share is stated once"
    assert 'def RenderProduct "Camera_wrist"' in scope and 'def RenderProduct "Camera_scene"' in scope
    assert f"<{WRIST_PRIM}>" in scope and f"<{SCENE_PRIM}>" in scope
    assert "resolution = (64, 48)" in scope and "resolution = (480, 270)" in scope


def test_a_products_name_is_its_own_cameras_and_no_other() -> None:
    """Two products may not share a prim path, because a prim path is what a frame is read back by."""
    assert ovrtx_renderer._product_path(WRIST_REL, ()) == WRIST_PRODUCT
    assert ovrtx_renderer._product_path(WRIST_REL, (WRIST_PRODUCT,)) == "/Render/Camera_wrist_2"
    # A camera whose own name is not a prim name still gets one, and a path with nothing to name it after still does.
    assert ovrtx_renderer._product_path("Robot/cam-1", ()) == "/Render/cam_1"
    assert ovrtx_renderer._product_path("/", ()) == "/Render/RenderProduct"


def test_a_product_is_built_from_the_cameras_own_spec() -> None:
    """Its cameras are the one mount cloned across the environments, and its frame is the tiles they make together."""
    camera = ovrtx_renderer._CameraRenderData(
        key=(WRIST_PRIM,),
        rel_path=WRIST_REL,
        product=WRIST_PRODUCT,
        spec=_spec(WRIST_REL),
        data=None,
    )
    product = ovrtx_renderer._product(camera)
    assert product.name == "Camera_wrist"
    assert product.camera_paths == tuple(f"/World/envs/env_{index}/{WRIST_REL}" for index in range(ENV_COUNT))
    assert (product.tiled_width, product.tiled_height) == _tiled_resolution(ENV_COUNT, 64, 48)
    assert product.minimal_mode is None, "colour alone is path traced, which is the vendored builder's own resolution"

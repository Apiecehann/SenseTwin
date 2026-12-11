"""The render products one RTX context loads: which product each camera draws through, and the text of them.

The one stage :class:`~deps.ovrtx_renderer.MultiViewOVRTXRenderer` loads holds a product per camera, so what that
stage is made of is the renderer's own subject and it is here rather than in the face: a camera's key, the product
prim path built from it, and the block :func:`~deps.ovrtx_renderer._render_scope` writes - the vendored builder's
own string, byte for byte (``tests/deps/test_ovrtx_stage.py``).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pxr.Usd  # noqa: F401  # before the RTX runtime, and that is the point (deps/ovrtx_renderer.py states why)

from isaaclab_ov.renderers.ovrtx_renderer import _resolve_rtx_minimal_mode
from isaaclab_ov.renderers.ovrtx_usd import _tiled_resolution, get_render_var_configs


ENV_0_PREFIX = "/World/envs/env_0/"
"""The environment root every camera of this backend has to sit under [-].

``ovrtx`` is handed one environment and clones it, so a product names one camera per environment and the camera is
stated relative to ``env_0``; the vendored backend refuses a camera outside it, and so does this one, in the same words.
"""


@dataclass(slots=True)
class _CameraRenderData:
    """Everything one camera's calls are routed by: the product it draws through, its binding, and its buffers.

    This is what :meth:`MultiViewOVRTXRenderer.create_render_data` hands upstream and takes back on every later call,
    which is the only thing that says which camera a call is about.

    Attributes:
        key: The camera's prim paths, which is how the backend finds it again.
        rel_path: That camera's path relative to the environment root, which is how its prims are named in the stage.
        product: The render product prim this camera's frame comes from (``/Render/<name>``).
        spec: The camera's own render spec, which its product is built from.
        data: The vendored backend's render data, which holds this camera's output buffers.
        binding: This camera's own ``omni:xform`` binding, once the context is loaded.
    """

    key: tuple[str, ...]
    rel_path: str
    product: str
    spec: Any
    data: Any
    binding: Any = None


def _camera_key(spec: Any) -> tuple[str, ...]:
    """Returns the camera a render spec describes, as the key its calls are routed by.

    The camera's **prim paths**, and not its name or its config: two views of one run differ by where their prims are
    (``/World/envs/env_0/Robot/panda_hand/Camera_wrist`` against ``/World/envs/env_0/Camera_scene``), and that path is
    what upstream's own renderer binds a camera by. One entry per environment, so a spec carrying several environments
    is still one camera.
    """
    return tuple(spec.camera_prim_paths)


def _product_path(rel_path: str, taken: tuple[str, ...]) -> str:
    """Returns the render product prim a camera draws through: its own name, and no other camera's.

    The vendored builder names every product ``/Render/RenderProduct``, which is one product however many cameras there
    are — and a product that names several cameras is one camera's state for all of them
    (``tests/integration/test_ovrtx_tiling.py``). So the name comes from the camera's own path, and one two cameras
    share is numbered, because a prim path is what a frame is read back by.
    """
    leaf = re.sub(r"\W", "_", rel_path.rstrip("/").rsplit("/", 1)[-1]) or "RenderProduct"
    path = f"/Render/{leaf}"
    suffix = 2
    while path in taken:
        path = f"/Render/{leaf}_{suffix}"
        suffix += 1
    return path


@dataclass(frozen=True, slots=True)
class _Product:
    """One render product, as the USD text that declares it needs it.

    Attributes:
        name: The product's prim name under ``/Render``, which is also how its frame is read back.
        camera_paths: The cameras tiled into it, one per environment - one **mount**, cloned across the environments,
            because a product carries one camera state and the mounts differ in theirs.
        tiled_width: The whole frame's width [px], the tile count of the environments included.
        tiled_height: The whole frame's height [px].
        minimal_mode: The runtime's minimal mode for the shading the camera asked for, or ``None`` for path tracing.
        render_vars: The render vars it resolves, ``(path, name, source)`` each, as the data types resolve them.
    """

    name: str
    camera_paths: tuple[str, ...]
    tiled_width: int
    tiled_height: int
    minimal_mode: int | None
    render_vars: tuple[tuple[str, str, str], ...]


def _product(camera: _CameraRenderData) -> _Product:
    """Returns what one camera's render product is, computed by the vendored builder's own two inputs.

    Every field is either the camera's own — its prims, its resolution, its data types — or the vendored module's own
    resolution of them: :func:`~isaaclab_ov.renderers.ovrtx_usd.get_render_var_configs` for the vars,
    ``_tiled_resolution`` for the frame one environment's tile makes, and ``_resolve_rtx_minimal_mode`` for the mode.
    This module resolves none of the three a second time.
    """
    spec = camera.spec
    data_types = list(spec.cfg.data_types or ["rgb"])
    render_vars = tuple(get_render_var_configs(data_types))
    tiled_width, tiled_height = _tiled_resolution(spec.num_instances, spec.cfg.width, spec.cfg.height)
    return _Product(
        name=camera.product.rsplit("/", 1)[-1],
        camera_paths=tuple(f"/World/envs/env_{index}/{camera.rel_path}" for index in range(spec.num_instances)),
        tiled_width=tiled_width,
        tiled_height=tiled_height,
        minimal_mode=_resolve_rtx_minimal_mode(data_types),
        render_vars=render_vars,
    )


def _product_block(product: _Product, transmission_bounces: int | None = None) -> str:
    """Returns one ``RenderProduct`` prim's text, exactly as the vendored builder writes it.

    Without an optical override this is byte for byte the upstream product: the api
    schema, the dome background, the ambient intensity, the render mode, the events it waits for — are the vendored
    builder's, and ``tests/deps/test_ovrtx_stage.py`` asserts that one product's scope built here is the string that
    builder returns. The only difference between two products here is the camera, the name and the resolution.
    """
    camera_list = ", ".join(f"<{path}>" for path in product.camera_paths)
    if product.minimal_mode is None:
        render_mode_lines = ['token omni:rtx:rendermode = "RealTimePathTracing"']
        if os.environ.get("SENSETWIN_OVRTX_RTXAA", "") == "1":
            render_mode_lines.append('token omni:rtx:post:dlss:execMode = "rtxaa"')
            render_mode_lines.append('token omni:rtx:post:aa:op = "rtxaa"')
            render_mode_lines.append('float omni:rtx:post:dlss:manualScaling = 1.0')
        if transmission_bounces is not None:
            render_mode_lines.append(
                f'int omni:rtx:rtpt:maxSpecularAndTransmissionBounces = {transmission_bounces}')
    else:
        render_mode_lines = [
            'token omni:rtx:rendermode = "Minimal"',
            f"int omni:rtx:minimal:mode = {product.minimal_mode}",
        ]
    render_mode = "\n        ".join(render_mode_lines)
    ordered_vars = ", ".join(f"<{path}>" for path, _, _ in product.render_vars)
    schemas = '["OmniRtxSettingsCommonAdvancedAPI_1", "OmniRtxSettingsRtAPI_1"]' if os.environ.get("SENSETWIN_OVRTX_RTXAA", "") == "1" else '["OmniRtxSettingsCommonAdvancedAPI_1"]'
    return f'''    def RenderProduct "{product.name}" (
        prepend apiSchemas = {schemas}
    ) {{
        rel camera = [{camera_list}]
        token omni:rtx:background:source:type = "domeLight"
        float omni:rtx:rt:ambientLight:intensity = 1.0
        {render_mode}
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        rel orderedVars = [{ordered_vars}]
        uniform int2 resolution = ({product.tiled_width}, {product.tiled_height})
    }}'''


def _render_scope(products: Sequence[_Product], *, transmission_bounces: int | None = None) -> str:
    """Returns the one ``Render`` scope the context is loaded with: every camera's product, and their vars beside it.

    **One scope, however many products.** Concatenating the vendored builder's output once per camera would put two
    ``def Scope "Render"`` blocks in one layer, and the runtime refuses the file for it - measured, ``open_usd`` answers
    "Duplicate prim 'Render' at '\\"Render\\"' in </Render>" - so the products are written into one scope here, with the
    vars they resolve stated once. One product's scope built by this function is the vendored builder's own string, and
    a test asserts it (``tests/deps/test_ovrtx_stage.py``).
    """
    if transmission_bounces is not None and (
        type(transmission_bounces) is not int or transmission_bounces < 1
    ):
        raise ValueError('transmission_bounces must be a positive integer')
    blocks = "\n\n".join(_product_block(product, transmission_bounces) for product in products)
    render_vars: list[tuple[str, str, str]] = []
    for product in products:
        for var in product.render_vars:
            if var not in render_vars:
                render_vars.append(var)
    var_defs = "\n".join(
        f'''        def RenderVar "{name}"
        {{
            uniform string sourceName = "{source}"
        }}'''
        for _, name, source in render_vars
    )
    return f'''
def Scope "Render"
{{
{blocks}

    def "Vars"
    {{
{var_defs}
    }}
}}
'''

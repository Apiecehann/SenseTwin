"""What an episode's draw changes on a stage: the rig's attributes, a surface's colour, a map's texture and the sky.

:func:`write_light_rig`, :func:`write_paint`, :func:`write_texture` and :func:`write_sky` are the four writes
``tasks.env_appearance`` makes through this tier, and :func:`set_attributes` is the one attribute write they share;
:func:`map_file` is the file a drawn map is read from, which is why the process-wide texture directory is here. They
are together because a draw is one statement per frame. Every name is re-exported by
``hardware/sensors/stage_appearance.py``.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sensetwin.sim.backends.visual import author_display_color, srgb_to_linear
from sensetwin.sensors.vision.appearance import LightState, MapState, PaintState
from sensetwin.sensors.vision.stage_appearance_lights import _as_gf, light_orientation
from sensetwin.sensors.vision.stage_appearance_names import STAGE_LIGHT_LEVEL, STAGE_RIG_FIELD_PREFIX
from sensetwin.sensors.vision.stage_appearance_rig import StageRig
from sensetwin.sensors.vision.stage_appearance_surfaces import _material_shaders


def write_light_rig(
    rig: StageRig,
    lights: Sequence[LightState],
    *,
    origins: Sequence[Sequence[float]],
    replace_dome: bool = True,
) -> None:
    """Writes a drawn rig onto the prims a scene built, replacing whatever they held.

    One attribute set per light: its **intensity** — :data:`STAGE_LIGHT_LEVEL` when the draw says it is on and ``0``
    when it does not, which is the tracer's ``chance`` control — and, for a spot, its **position** and **direction** in
    its own environment's frame. A directional light's position is not written, because parallel rays have none
    (``docs/envs/appearance.md``). The scene's own light is authored to intensity 0
    for the same reason the tracer's rig
    *replaces* the renderer's own light rather than adding to it: one statement of what lights the scene.

    Args:
        rig: The rig a scene built.
        lights: The drawn lights, one per directional light and one per environment per spot, from
            :func:`tasks.appearance.sample_lighting`.
        origins: One world position per environment [m], indexed by :attr:`LightState.world`.
        replace_dome: Whether to turn the scene's own light off, which is what a rig drawn *instead* of it means. A run
            that also states a sky keeps it on: the dome is the surface the sky is drawn on.

    Raises:
        ValueError: If a drawn light names a rig key the scene built no prim for, or a spot's environment has no
            origin — a light in a frame that does not exist cannot be placed.
    """
    from pxr import Gf, Sdf

    stage = rig.stage
    for drawn in lights:
        entry = rig.light(drawn.name)
        if entry is None or not entry.prims:
            raise ValueError(
                f"the rig draws a light named {drawn.name!r} and the scene built none: a rig light is a scene entity "
                f"(tasks.kit.bind_appearance), so a light that is not in the scene is a light no frame is lit by"
            )
        index = 0 if drawn.world is None else int(drawn.world)
        if index >= len(entry.prims):
            raise ValueError(
                f"light {drawn.name!r} is drawn for environment {drawn.world} and the scene built {len(entry.prims)} "
                f"prim(s) for it: a light in a frame that does not exist cannot be placed"
            )
        values: dict[str, Any] = {
            "inputs:intensity": (
                float(STAGE_LIGHT_LEVEL.get(entry.kind, 1.0)) if drawn.active else 0.0,
                Sdf.ValueTypeNames.Float,
            ),
            "xformOp:orient": (
                Gf.Quatf(*_as_gf(light_orientation(drawn.direction))),
                Sdf.ValueTypeNames.Quatf,
            ),
        }
        if entry.kind == "spot":
            if drawn.world is None or index >= len(origins):
                raise ValueError(
                    f"light {drawn.name!r} is a spot, which is placed in an environment, and "
                    f"{drawn.world!r} is not one of the {len(origins)} this scene has"
                )
            origin = [float(value) for value in origins[index]]
            values["xformOp:translate"] = (
                Gf.Vec3d(*[origin[axis] + float(drawn.position[axis]) for axis in range(3)]),
                Sdf.ValueTypeNames.Double3,
            )
        set_attributes(entry.paths[index], values, stage=stage)
    if replace_dome and rig.dome is not None and lights:
        set_attributes(
            str(rig.dome.GetPath()),
            {"inputs:intensity": (0.0, Sdf.ValueTypeNames.Float)},
            stage=stage,
        )


def set_attributes(path: str, values: Mapping[str, Any], *, stage: Any) -> None:
    """Writes attributes onto a prim, creating any that is not there yet.

    The one write this module makes on a light: an attribute a frame re-reads, which is the whole difference between a
    light that is drawn and one that is not (the module docstring).

    Args:
        path: The prim to write on.
        values: Attribute name to ``(value, type)``, the type being what to create a missing attribute as.
        stage: The stage to author into.
    """
    prim = stage.GetPrimAtPath(path)
    for name, (value, kind) in values.items():
        attribute = prim.GetAttribute(name)
        if not attribute.IsValid():
            attribute = prim.CreateAttribute(name, kind)
        attribute.Set(value)


def write_paint(stage: Any, painted: Sequence[PaintState], paths: Mapping[int, str]) -> None:
    """Writes drawn colours onto the surfaces they were drawn for.

    ``primvars:displayColor`` is the tracer's own route to a body's colour (``deps.visual``) and the RTX renderer reads
    it too — measured on the play scene, a cup painted magenta there went from **0** to **306** of its pixels — so this is
    one primvar per named surface. A surface that binds a **material** is given the colour on that material's own diffuse
    input as well, because a bound material is drawn in preference to the primvar: measured on the same cup, a bound
    ``UsdPreviewSurface`` at magenta read **309** magenta pixels, and repainting it blue dropped them to **5**.

    Args:
        stage: The USD stage.
        painted: The rows to write; each ``colour`` is in the model's sRGB-encoded convention.
        paths: Row index to prim path, from :func:`stage_surfaces`.
    """
    from pxr import Gf, UsdShade

    for row in painted:
        path = paths.get(int(row.index))
        if path is None:
            continue
        linear = tuple(srgb_to_linear(float(channel)) for channel in row.colour)
        author_display_color(path, linear, stage=stage)
        prim = stage.GetPrimAtPath(path)
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not bound:
            continue
        for shader in _material_shaders(bound):
            for item in shader.GetInputs():
                name = item.GetFullName()
                if "diffuse_color_constant" in name or name in ("inputs:diffuseColor", "inputs:displayColor"):
                    item.Set(Gf.Vec3f(*linear))


def write_texture(
    stage: Any,
    drawn: Sequence[MapState],
    paths: Mapping[int, str],
    *,
    colours: Mapping[int, Sequence[float]],
) -> None:
    """Writes drawn maps onto the surfaces they were drawn for, as the material's own texture.

    The map is written as a **file** — a texture is one — and the file is the composed albedo: the tracer *multiplies* a
    map into a shape's colour row, and the graph this tier writes has no multiply node, so the product is baked into
    the image and read with ``sourceColorSpace = "raw"`` (no decode), which is what makes both backends shade the same
    surface. The material this binds is this tier's own, so a surface whose asset bound one is drawn with the drawn map
    instead of it — which is what a texture draw asks for.

    Args:
        stage: The USD stage.
        drawn: The maps to draw, from :func:`tasks.appearance.sample_texture`.
        paths: Row index to prim path, from :func:`stage_surfaces`.
        colours: Row index to the colour that row is being drawn in, in the model's sRGB-encoded convention — the paint
            this episode drew where there is one, and the authored colour otherwise. A map is a *pattern over* that
            colour on the tracer, so the file has to carry the product
            (``docs/envs/appearance.md``).
    """
    from pxr import Sdf, UsdShade

    for state in drawn:
        path = paths.get(int(state.index))
        if path is None or state.image is None:
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            continue
        colour = colours.get(int(state.index), (1.0, 1.0, 1.0))
        image = map_file(state.image, colour)
        material_path = f"{path}/{STAGE_RIG_FIELD_PREFIX}material".replace("__", "_")
        material = UsdShade.Material.Define(stage, material_path)
        surface = UsdShade.Shader.Define(stage, f"{material_path}/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        reader = UsdShade.Shader.Define(stage, f"{material_path}/stReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        transform = UsdShade.Shader.Define(stage, f"{material_path}/stTransform")
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(
            (float(state.repeat[0]), float(state.repeat[1]))
        )
        texture = UsdShade.Shader.Define(stage, f"{material_path}/texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(image))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(transform.ConnectableAPI(), "out")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb"
        )
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


_TEXTURE_DIRECTORY: Path | None = None
"""Where drawn maps are written [-], created on first use: one directory per process."""


def map_file(pixels: Any, colour: Sequence[float]) -> Path:
    """Returns the PNG a drawn map is read from, writing it once per (image, colour) [-].

    One directory per process and one file per image's own bytes: a draw names an image and a tiling, the environments
    of a wave draw the same image, and the file is keyed by the image rather than by the surface — the same
    deduplication the tracer's texture table makes, one level over. The image is the **product** of the map and the
    row's colour, because that product is the albedo both backends shade.

    Args:
        pixels: The map's pixels, ``(h, w, 4)`` ``uint8``, from :func:`sensetwin.sensors.appearance.map_image`.
        colour: The row's colour in the model's sRGB-encoded convention [-].

    Returns:
        The file the texture reads.
    """
    global _TEXTURE_DIRECTORY

    import numpy as np
    from PIL import Image

    if _TEXTURE_DIRECTORY is None:
        _TEXTURE_DIRECTORY = Path(tempfile.mkdtemp(prefix="osl-stage-maps-"))
    lines = [srgb_to_linear(float(channel)) for channel in colour]
    composed = np.clip(pixels[:, :, :3].astype(np.float64) * np.array(lines, dtype=np.float64), 0.0, 1.0)
    encoded_bytes = np.rint(composed * 255.0).astype(np.uint8)
    digest = hashlib.sha1(encoded_bytes.tobytes()).hexdigest()[:16]
    path = _TEXTURE_DIRECTORY / f"{digest}.png"
    if not path.is_file():
        Image.fromarray(encoded_bytes, "RGB").save(path)
    return path


def write_sky(stage: Any, sky: Any, *, dome: Any | None, image: str | None = None) -> None:
    """Draws a sky as the scene's own light: its texture, or a flat sky when the sky states no map.

    A ``DomeLight`` **is** an environment map, so where the tracer needs a ball the camera stands inside, this needs
    nothing new: the equirectangular map is the dome's ``inputs:texture:file`` at ``latlong``. ``SkyCfg.radius`` and
    ``SkyCfg.segments`` are the *ball's* own numbers and are not read here — a dome stands at infinity, which is what a
    sky box wanted in the first place — and the dome's own intensity is left alone, because it is also the scene's
    light.

    Args:
        stage: The USD stage.
        sky: The sky config, a :class:`tasks.appearance.SkyCfg`.
        dome: The scene's own light prim, or ``None`` for a scene that declares none.
        image: The map's path, or ``None`` for a flat sky in the dome's own colour. Resolved by the caller, which is
            where a config's own path is checked (``tasks.appearance.AppearanceCfg.verify``).
    """
    del sky
    if dome is None:
        return
    from pxr import Sdf

    values: dict[str, Any] = (
        {
            "inputs:texture:file": (Sdf.AssetPath(str(image)), Sdf.ValueTypeNames.Asset),
            "inputs:texture:format": ("latlong", Sdf.ValueTypeNames.Token),
        }
        if image
        else {
            "inputs:texture:file": (Sdf.AssetPath(""), Sdf.ValueTypeNames.Asset),
            "inputs:texture:format": ("automatic", Sdf.ValueTypeNames.Token),
        }
    )
    set_attributes(str(dome.GetPath()), values, stage=stage)

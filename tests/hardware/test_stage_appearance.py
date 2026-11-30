"""The appearance written into a stage: the paths, the orientations, the primvar and the map file.

`tests/hardware/test_appearance_tier.py` is the tracer's half of the same subject and this file is the stage's, and
both are **unit** tests: ``pxr`` builds its own stage here, so every path, every attribute and every conversion is
measured without a GPU, without a scene and without an app. What needs the application — that a light prim authored
after the camera sensor initialized does *not* reach the frame, and that one authored with the scene does — is measured
in ``tests/integration/test_isaac_rtx_render.py``, which runs only inside one, and stated in ``docs/04-hardware`` §9.1.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("pxr")

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade  # noqa: E402

from hardware.sensors.appearance import LightState, PaintState, map_image  # noqa: E402
from hardware.sensors.renderers import APPEARANCE_NONE, APPEARANCE_STAGE, APPEARANCE_TRACER, RENDERERS  # noqa: E402
from hardware.sensors.stage_appearance import (  # noqa: E402
    SPOT_CONE_HALF_ANGLE_DEG,
    STAGE_DOME_PATH,
    STAGE_LIGHT_LEVEL,
    STAGE_RIG_FIELD_PREFIX,
    light_orientation,
    map_file,
    rig_fields,
    stage_light_path,
    stage_map_rows,
    stage_surfaces,
    write_light_rig,
    write_paint,
    write_sky,
)
from tasks.appearance import LightingCfg  # noqa: E402


def _stage():
    """Returns an empty stage of its own, which is what a unit test authors into."""
    return Usd.Stage.CreateInMemory()


def _rotate(quaternion, vector) -> tuple[float, float, float]:
    """Returns `vector` rotated by an ``(x, y, z, w)`` quaternion [-], for checking an orientation's own axes."""
    x, y, z, w = (float(value) for value in quaternion)
    matrix = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return tuple(sum(matrix[row][column] * float(vector[column]) for column in range(3)) for row in range(3))


def test_a_rig_light_is_a_prim_where_its_kind_says_it_is() -> None:
    """One prim for the scene or one per environment, which is the tracer's own shape of a rig.

    A directional light's rays are parallel, so its position means nothing and one prim answers for every environment;
    a spot's position is stated in an environment's frame, so it is one prim per environment
    (``docs/04-hardware`` §9). The prim's name is the rig key, because that is the name a report can use.
    """
    assert stage_light_path("key", "directional") == "/World/Appearance/key"
    assert stage_light_path("lamp", "spot") == "{ENV_REGEX_NS}/Appearance/lamp"
    assert stage_light_path("lamp", "spot", env_prim_path="/World/envs/env_.*") == "/World/envs/env_.*/Appearance/lamp"
    assert stage_light_path("a b/c", "directional") == "/World/Appearance/a_b_c", "a prim name holds neither"
    with pytest.raises(ValueError, match="one of"):
        stage_light_path("key", "laser")


def test_a_light_emits_along_its_own_minus_z() -> None:
    """The convention the orientation is built for, checked by rotating the axis rather than by trusting the basis.

    Measured on the app: an identity-oriented ``DistantLight`` lights the table from above, so a light's -Z is the way
    it points — and ``draw.direction`` is stated as the way a light points, so the rotation has to take that axis onto
    it exactly. A basis built in the other handedness would still be a rotation, and would light the scene from behind.
    """
    for direction in ((0.0, 0.0, -1.0), (-1.0, 1.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.2)):
        length = math.sqrt(sum(value * value for value in direction))
        unit = tuple(value / length for value in direction)
        emitted = _rotate(light_orientation(direction), (0.0, 0.0, -1.0))
        assert emitted == pytest.approx(unit, abs=1e-6), direction
    with pytest.raises(ValueError, match="zero vector"):
        light_orientation((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="three components"):
        light_orientation((1.0, 0.0))


def test_a_rig_becomes_one_scene_field_per_light_authored_off() -> None:
    """The fields a scene carries, and the one thing they have in common: no light is on before a draw says so.

    A scene field *is* an entity, and a rig's prims have to be built with the scene — a light authored at a reset does
    not reach the frame (``docs/04-hardware`` §9.1). Every one is authored at intensity 0 for the same reason: the rig
    a config declares is a statement *with a draw*, so a scene whose lights were authored on would light the frames
    before the first reset with lights no episode chose.
    """
    rig = LightingCfg(enabled=True)
    fields = dict(rig_fields(rig))
    assert set(fields) == {f"{STAGE_RIG_FIELD_PREFIX}key", f"{STAGE_RIG_FIELD_PREFIX}lamp"}
    assert fields[f"{STAGE_RIG_FIELD_PREFIX}key"].prim_path == "/World/Appearance/key"
    assert fields[f"{STAGE_RIG_FIELD_PREFIX}lamp"].prim_path == "{ENV_REGEX_NS}/Appearance/lamp"
    assert fields[f"{STAGE_RIG_FIELD_PREFIX}key"].spawn.prim_type == "DistantLight"
    assert fields[f"{STAGE_RIG_FIELD_PREFIX}lamp"].spawn.prim_type == "SpotLight"
    assert float(fields[f"{STAGE_RIG_FIELD_PREFIX}key"].spawn.intensity) == 0.0
    assert float(fields[f"{STAGE_RIG_FIELD_PREFIX}lamp"].spawn.cone_half_angle_deg) == SPOT_CONE_HALF_ANGLE_DEG


def test_a_drawn_rig_writes_intensity_position_and_direction_and_turns_the_dome_off() -> None:
    """What an episode's draw changes, read back off the prims it changed.

    Every number is the draw's own: ``chance`` decides whether a light is *on*, which a USD light has to be told as an
    intensity because it has one and the tracer does not; a spot is placed in its own environment's frame; and a
    directional light keeps its position, because parallel rays have none. The scene's own light goes to 0, for the
    reason the tracer's rig *replaces* the renderer's own light rather than adding to it.
    """
    stage = _stage()
    UsdLux.DistantLight.Define(stage, "/World/Appearance/key").CreateIntensityAttr(0.0)
    for world in (0, 1):
        stage.DefinePrim(f"/World/envs/env_{world}/Appearance/lamp", "SpotLight").CreateAttribute(
            "inputs:intensity", Sdf.ValueTypeNames.Float
        ).Set(0.0)
    dome = UsdLux.DomeLight.Define(stage, STAGE_DOME_PATH)
    dome.CreateIntensityAttr(1500.0)
    rig = _rig(stage)

    write_light_rig(
        rig,
        (
            LightState(name="key", kind="directional", active=True, position=(0, 0, 0), direction=(-1, 1, -1), world=None),
            LightState(
                name="lamp",
                kind="spot",
                active=True,
                position=(0.5, 0.0, 1.6),
                direction=(0.0, 0.0, -1.0),
                world=1,
            ),
        ),
        origins=((0.0, 0.0, 0.0), (2.5, 0.0, 0.0)),
    )
    key = stage.GetPrimAtPath("/World/Appearance/key")
    lamp = stage.GetPrimAtPath("/World/envs/env_1/Appearance/lamp")
    idle = stage.GetPrimAtPath("/World/envs/env_0/Appearance/lamp")
    assert float(key.GetAttribute("inputs:intensity").Get()) == STAGE_LIGHT_LEVEL["directional"]
    assert float(lamp.GetAttribute("inputs:intensity").Get()) == STAGE_LIGHT_LEVEL["spot"]
    assert float(idle.GetAttribute("inputs:intensity").Get()) == 0.0, "a light the draw did not name stays off"
    assert float(dome.GetIntensityAttr().Get()) == 0.0, "a rig replaces the scene's own light"
    translated = lamp.GetAttribute("xformOp:translate").Get()
    assert tuple(translated) == (2.5 + 0.5, 0.0, 1.6), "a spot is placed in its own environment's frame"
    for prim, direction in ((lamp, (0.0, 0.0, -1.0)), (key, (-1.0, 1.0, -1.0))):
        quaternion = prim.GetAttribute("xformOp:orient").Get()
        got = _rotate((quaternion.imaginary[0], quaternion.imaginary[1], quaternion.imaginary[2], quaternion.real),
                      (0.0, 0.0, -1.0))
        length = math.sqrt(sum(value * value for value in direction))
        assert got == pytest.approx(tuple(value / length for value in direction), abs=1e-5)

    write_light_rig(rig, (LightState("key", "directional", False, (0, 0, 0), (-1, 1, -1), None),), origins=())
    assert float(key.GetAttribute("inputs:intensity").Get()) == 0.0, "an inactive light is off, whatever its level is"


def test_a_rig_drawn_for_a_light_the_scene_did_not_build_is_refused() -> None:
    """A draw about a prim that does not exist is a light no frame is lit by, and it is said so by name.

    The prims are what a *scene* builds (``tasks.kit.bind_appearance``), so a rig whose field was never written — a
    config that named the backend after the scene was already bound, or a scene that dropped the field — resolves to no
    prims at all, and the refusal is the one thing that keeps that from being a silent dark frame.
    """
    from hardware.sensors.stage_appearance import stage_rig

    stage = _stage()
    UsdLux.DomeLight.Define(stage, STAGE_DOME_PATH).CreateIntensityAttr(1500.0)
    rig = stage_rig(stage, "/World/envs/env_.*", LightingCfg(enabled=True))
    assert [entry.paths for entry in rig.lights] == [(), ()], "no scene entity, no prim"
    with pytest.raises(ValueError, match="built none"):
        write_light_rig(rig, (LightState("key", "directional", True, (0, 0, 0), (-1, 1, -1), None),), origins=())


def _rig(stage):
    """Returns the rig a two-light config resolves to on `stage`, with the prims its spawner would have made."""
    from hardware.sensors.stage_appearance import stage_rig

    rig = LightingCfg(enabled=True)
    UsdLux.DistantLight.Define(stage, "/World/Appearance/key").CreateIntensityAttr(0.0)
    for world in (0, 1):
        stage.DefinePrim(f"/World/envs/env_{world}/Appearance/lamp", "SpotLight").CreateAttribute(
            "inputs:intensity", Sdf.ValueTypeNames.Float
        ).Set(0.0)
    return stage_rig(stage, "/World/envs/env_.*", rig)


def test_a_paint_is_the_primvar_the_tracer_reads_and_the_material_it_binds() -> None:
    """Two writes, because the two renderers read different things and a bound material wins over the primvar.

    ``primvars:displayColor`` is the rule this tier's own colour pass reads for a body with no material, and the RTX
    renderer reads it too (measured: a cup painted magenta went from 0 to 306 of its pixels). A surface that binds a
    material is drawn from *that*, so the colour goes onto its diffuse input as well (measured on the same cup: 309
    magenta pixels, and repainting it blue dropped them to 5). The primvar's value is the row **decoded**, because the
    row is in the tracer's sRGB-encoded convention and a USD primvar is linear (``deps.visual``).
    """
    stage = _stage()
    mesh = UsdGeom.Cube.Define(stage, "/World/envs/env_0/Cup_yellow/geometry/mesh")
    mesh.CreateSizeAttr(1.0)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray).Set(
        [Gf.Vec3f(0.35, 0.18, 0.07)]
    )
    rows = stage_surfaces(stage)
    assert [row.label for row in rows] == ["/World/envs/env_0/Cup_yellow/geometry/mesh"]
    assert rows[0].world == 0
    assert rows[0].colour[0] == pytest.approx(0.626210, abs=1e-5), "the row is the encoded colour"

    paths = {row.index: row.label for row in rows}
    write_paint(stage, [PaintState(index=0, colour=(1.0, 0.0, 1.0))], paths)
    written = mesh.GetPrim().GetAttribute("primvars:displayColor").Get()[0]
    assert tuple(written) == pytest.approx((1.0, 0.0, 1.0)), "magenta is magenta in either convention"

    write_paint(stage, [PaintState(index=0, colour=rows[0].colour)], paths)
    held = mesh.GetPrim().GetAttribute("primvars:displayColor").Get()[0]
    assert tuple(held) == pytest.approx((0.35, 0.18, 0.07), abs=1e-5), (
        "a draw that changes nothing leaves the surface where it was: the row and the primvar are inverses"
    )

    material = UsdShade.Material.Define(stage, "/World/envs/env_0/Cup_yellow/geometry/material")
    shader = UsdShade.Shader.Define(stage, "/World/envs/env_0/Cup_yellow/geometry/material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.35, 0.18, 0.07))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    write_paint(stage, [PaintState(index=0, colour=(1.0, 0.0, 1.0))], paths)
    assert tuple(shader.GetInput("diffuseColor").Get()) == pytest.approx((1.0, 0.0, 1.0)), (
        "a bound material is what the frame is drawn from, so it is painted too"
    )


def test_a_surface_is_a_gprim_under_an_environment_and_a_map_needs_uvs() -> None:
    """What a draw can name, and what can wear a map: the tier's own rules, asked of the stage instead of the model.

    An expression matches a surface's *label*, which is its prim path — the same string a model's shape label is — so a
    paint's or a map's entry means the same thing on either appearance. A map additionally needs a UV set, which is
    where a surface's ``primvars:st`` either is or is not (``docs/02-tasks`` §10.2).
    """
    stage = _stage()
    gprim = UsdGeom.Cube.Define(stage, "/World/envs/env_1/Cup_blue/geometry/mesh")
    gprim.CreateSizeAttr(1.0)
    UsdGeom.PrimvarsAPI(gprim).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray).Set(
        [Gf.Vec3f(0.2, 0.4, 0.6)]
    )
    quad = UsdGeom.Mesh.Define(stage, "/World/envs/env_0/Vase/geometry/mesh")
    quad.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(1, 1, 0)])
    quad.CreateFaceVertexCountsAttr([3])
    quad.CreateFaceVertexIndicesAttr([0, 1, 2])
    UsdGeom.PrimvarsAPI(quad).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray).Set(
        [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1)]
    )
    UsdGeom.Xform.Define(stage, "/World/envs/env_0/NotASurface")

    rows = stage_surfaces(stage)
    assert [row.label for row in rows] == [
        "/World/envs/env_1/Cup_blue/geometry/mesh",
        "/World/envs/env_0/Vase/geometry/mesh",
    ], "an Xform is not a gprim and is not a surface"
    assert [row.world for row in rows] == [1, 0]
    assert [row.index for row in rows] == [0, 1]
    assert [row.label for row in stage_map_rows(stage, rows)] == ["/World/envs/env_0/Vase/geometry/mesh"]
    assert rows[1].colour == pytest.approx((0.461356, 0.461356, 0.461356), abs=1e-5), (
        "no material and no primvar is the tier's own 18 % grey, in the row's encoded convention"
    )


def test_a_map_file_is_the_product_the_tracer_would_shade() -> None:
    """The composition the graph cannot make: the map multiplied by the row's colour, in the row's own convention.

    The tracer multiplies a map into a shape's colour row, and the tracer's row is what it shades with — so the product
    is the albedo, the image carries it, and the texture reads it with ``sourceColorSpace = "raw"`` so nothing decodes
    it again. Two rows that differ draw two files, and the same row draws one.
    """
    pixels = map_image("checker", size=4, squares=2)
    dark = map_file(pixels, (0.0, 0.0, 0.0))
    light = map_file(pixels, (1.0, 1.0, 1.0))
    assert dark != light, "the product carries the colour, so two colours are two files"
    assert map_file(pixels, (1.0, 1.0, 1.0)) == light, "the same image and colour is one file"

    from PIL import Image

    import numpy as np

    white = np.asarray(Image.open(light).convert("RGB"))
    assert white.max() == 255 and white.min() == 0, "a white row draws the map's own bytes"
    black = np.asarray(Image.open(dark).convert("RGB"))
    assert black.max() == 0, "a black row draws nothing, whatever the map says"


def test_a_sky_is_the_dome_the_scene_already_has() -> None:
    """A ``DomeLight`` *is* an environment map, so a sky needs no ball: the map becomes the dome's own texture.

    The tracer has no background — a ray that hits nothing writes a colour baked into its kernel — so a sky there is a
    ball the camera stands inside (``docs/04-hardware`` §9). A prim-reading backend already has the prim that means
    "environment", and ``SkyCfg.radius`` and ``segments`` are the *ball's* numbers, which is why they are not read here.
    """
    stage = _stage()
    dome = UsdLux.DomeLight.Define(stage, STAGE_DOME_PATH)
    dome.CreateIntensityAttr(1500.0)
    from tasks.appearance import SkyCfg

    write_sky(stage, SkyCfg(image="panorama.jpg"), dome=dome.GetPrim(), image="panorama.jpg")
    assert str(dome.GetTextureFileAttr().Get().path) == "panorama.jpg"
    assert dome.GetTextureFormatAttr().Get() == "latlong"
    assert float(dome.GetIntensityAttr().Get()) == 1500.0, "the dome's own light is the scene's, and a sky leaves it"
    write_sky(stage, SkyCfg(), dome=dome.GetPrim(), image=None)
    assert dome.GetTextureFormatAttr().Get() == "automatic", "no map is a flat sky in the dome's own colour"
    write_sky(stage, SkyCfg(), dome=None, image=None)


def test_the_three_appearances_are_named_and_a_statement_follows_the_name() -> None:
    """The registry is where "which appearance" is a fact, so a caller never tests a backend's name.

    One appearance is the tracer's own arrays, one is the stage's lights and materials, and one is nothing this tier
    writes — and a run that states an appearance beside *that* one is refused rather than drawn and ignored
    (``docs/04-hardware`` §9.1).
    """
    kinds = {name: spec.draws_appearance for name, spec in RENDERERS.items()}
    assert kinds["newton_warp"] == APPEARANCE_TRACER
    assert kinds["isaac_rtx"] == APPEARANCE_STAGE
    assert kinds["ovrtx"] == APPEARANCE_STAGE
    assert len({APPEARANCE_TRACER, APPEARANCE_STAGE, APPEARANCE_NONE}) == 3

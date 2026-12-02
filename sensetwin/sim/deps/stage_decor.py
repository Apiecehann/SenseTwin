"""USD-only visual room and seeded workbench materials (docs/02-tasks §14).

Authored after Newton builds its collision model: decoration changes no contacts.
The source room is checked for physics APIs before it is referenced.
"""

from pathlib import Path

import numpy as np
from isaaclab.sim.utils import get_current_stage
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade


def _material(stage, path, colour, roughness=0.5, metallic=0.0, image=None):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*colour)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if image:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, path + "/Texture")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(image))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        transform = UsdShade.Shader.Define(stage, path + "/UVTransform")
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(
            Gf.Vec2f(1.5, 1.0)
        )
        transform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(
            Gf.Vec2f(0.0, 0.0)
        )
        transform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(0.0)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            transform.ConnectableAPI(), "result"
        )
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        shader.GetInput("diffuseColor").ConnectToSource(texture.ConnectableAPI(), "rgb")
        for channel, target, output in (("NormalGL", "normal", "rgb"),):
            sibling = Path(str(image).replace("_Color.jpg", f"_{channel}.jpg"))
            if sibling != Path(image) and sibling.is_file():
                tex = UsdShade.Shader.Define(stage, path + "/" + channel)
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(sibling))
                tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                    transform.ConnectableAPI(), "result"
                )
                if target == "normal":
                    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                        Gf.Vec4f(2, 2, 2, 1)
                    )
                    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(
                        Gf.Vec4f(-1, -1, -1, 0)
                    )
                inp = shader.CreateInput(
                    target,
                    Sdf.ValueTypeNames.Normal3f
                    if target == "normal"
                    else Sdf.ValueTypeNames.Float,
                )
                inp.ConnectToSource(tex.ConnectableAPI(), output)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def _box(stage, path, centre, size, material):
    # Explicit face UVs make the top material portable across USD renderers.
    x, y, z = (v / 2 for v in size)
    points = [
        (-x, -y, -z),
        (x, -y, -z),
        (x, y, -z),
        (-x, y, -z),
        (-x, -y, z),
        (x, -y, z),
        (x, y, z),
        (-x, y, z),
    ]
    indices = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*centre))
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _wood(seed, directory):
    """Return a checksum-pinned CC0 colour map, extracting only named PBR maps."""
    from zipfile import ZipFile

    from sensetwin.assets.cache import cache_root

    directory.mkdir(parents=True, exist_ok=True)
    name = ("Wood050", "Wood051")[int(np.random.default_rng(seed).integers(2))]
    archive = cache_root() / "workbench_materials" / f"{name}_1K-JPG.zip"
    with ZipFile(archive) as source:
        for channel in ("Color", "NormalGL"):
            filename = f"{name}_1K-JPG_{channel}.jpg"
            path = directory / filename
            if not path.exists():
                path.write_bytes(source.read(filename))
    return directory / f"{name}_1K-JPG_Color.jpg"


def _wood_variation(stage, root, seed, material="Oak"):
    rng = np.random.default_rng(seed)
    texture = stage.GetPrimAtPath(root + f"/Materials/{material}/Texture")
    texture.CreateAttribute("inputs:scale", Sdf.ValueTypeNames.Float4).Set(
        Gf.Vec4f(*rng.uniform(0.85, 1.08, 3), 1.0)
    )
    uv = stage.GetPrimAtPath(root + f"/Materials/{material}/UVTransform")
    uv.GetAttribute("inputs:translation").Set(Gf.Vec2f(*rng.uniform(0, 1, 2)))
    uv.GetAttribute("inputs:rotation").Set(float(rng.choice((0.0, 90.0))))


def _find_environment_table(stage, world):
    """Returns the Table prim for one environment, including wrapped scenes."""
    direct = stage.GetPrimAtPath(f"/World/envs/env_{world}/Table")
    if direct and direct.IsValid():
        return direct

    env_root = stage.GetPrimAtPath(f"/World/envs/env_{world}")
    if not env_root or not env_root.IsValid():
        return None
    return next(
        (
            prim
            for prim in Usd.PrimRange(env_root)
            if prim.GetName() == "Table"
        ),
        None,
    )


def factory_workbench(env, room: Path, *, seed: int, texture_dir: Path):
    source = Usd.Stage.Open(str(room.resolve()))
    if any(
        p.HasAPI(UsdPhysics.RigidBodyAPI)
        or p.HasAPI(UsdPhysics.CollisionAPI)
        or p.IsA(UsdPhysics.Joint)
        for p in source.Traverse()
    ):
        raise ValueError(
            "visual room contains physics APIs; use its scene_visual layer"
        )
    stage = get_current_stage()
    rng = np.random.default_rng(seed)
    for world in range(env.num_envs):
        origin = np.asarray(env.scene.env_origins[world].tolist())
        root = f"/World/envs/env_{world}/Scenery"
        xform = UsdGeom.Xform.Define(stage, root)
        xform.AddTranslateOp().Set(Gf.Vec3d(*origin))
        backdrop = UsdGeom.Xform.Define(stage, root + "/Room")
        backdrop.GetPrim().GetReferences().AddReference(str(room.resolve()))
        backdrop.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.8))
        # The large source room carries 45 ceiling panels at 15000 intensity.
        # Scale their stage opinions for this close workbench camera.
        for prim in Usd.PrimRange(backdrop.GetPrim()):
            if prim.HasAPI(UsdLux.LightAPI):
                intensity = prim.GetAttribute("inputs:intensity")
                if intensity and intensity.Get() is not None:
                    intensity.Set(float(intensity.Get()) * 0.08)
        wood = _material(
            stage,
            root + "/Materials/Oak",
            (1, 1, 1),
            roughness=0.72,
            image=_wood(seed + world, texture_dir),
        )
        _wood_variation(stage, root, seed + world)
        env_root = f"/World/envs/env_{world}"
        if stage.GetPrimAtPath(env_root + "/TableTop/slab"):
            from sensetwin.sim.deps.stage_furniture import furniture_wood

            furniture = _material(
                stage,
                root + "/Materials/Furniture",
                (1, 1, 1),
                roughness=0.65,
                image=_wood(seed + world + 31, texture_dir),
            )
            _wood_variation(stage, root, seed + world + 31, "Furniture")
            furniture_wood(stage, env_root, furniture, _box)
        steel = _material(
            stage,
            root + "/Materials/Steel",
            (0.045, 0.055, 0.065),
            roughness=0.3,
            metallic=0.72,
        )
        # Original tabletop remains the physical collider; this surface occupies
        # exactly its visible volume and adds UVs without changing dynamics.
        table_root = _find_environment_table(stage, world)
        # The geometry scope may be untyped; hide the imageable table root so
        # every descendant is hidden while its already-built collider remains.
        if table_root is not None and table_root.IsValid():
            UsdGeom.Imageable(table_root).MakeInvisible()
        centre = tuple(env.cfg.scene.table.init_state.pos)
        size = tuple(env.cfg.scene.table.spawn.size)
        _box(stage, root + "/Bench/Top", centre, size, wood)
        for i, (dx, dy) in enumerate(
            ((-0.49, -0.29), (-0.49, 0.29), (0.49, -0.29), (0.49, 0.29))
        ):
            _box(
                stage,
                root + f"/Bench/Leg{i}",
                (centre[0] + dx, centre[1] + dy, -0.42),
                (0.045, 0.045, 0.74),
                steel,
            )
        for i, dy in enumerate((-0.29, 0.29)):
            _box(
                stage,
                root + f"/Bench/Rail{i}",
                (centre[0], centre[1] + dy, -0.20),
                (1.02, 0.035, 0.045),
                steel,
            )
        key = UsdLux.RectLight.Define(stage, root + "/Key")
        key.CreateWidthAttr(0.85)
        key.CreateHeightAttr(0.65)
        key.CreateIntensityAttr(float(rng.uniform(1000, 1400)))
        key.CreateColorAttr(Gf.Vec3f(1, 0.94, 0.86))
        UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(0.35, -0.4, 1.5))
        fill = UsdLux.RectLight.Define(stage, root + "/Fill")
        fill.CreateWidthAttr(1.2)
        fill.CreateHeightAttr(1.2)
        fill.CreateIntensityAttr(500)
        fill.CreateColorAttr(Gf.Vec3f(0.84, 0.91, 1))
        UsdGeom.Xformable(fill).AddTranslateOp().Set(Gf.Vec3d(-0.5, 0.7, 1.6))
    dome = stage.GetPrimAtPath("/World/Light")
    if dome:
        dome.GetAttribute("inputs:intensity").Set(220.0)


def vary_factory(env, *, seed, worlds, texture_dir):
    """Change existing visual materials only; the physics model is untouched."""
    stage = get_current_stage()
    for world in worlds:
        root = f"/World/envs/env_{world}/Scenery"
        if not stage.GetPrimAtPath(root + "/Materials/Oak/Texture"):
            continue
        for material, offset in (("Oak", 0), ("Furniture", 31)):
            path = root + "/Materials/" + material
            texture = stage.GetPrimAtPath(path + "/Texture")
            if not texture:
                continue
            colour = _wood(seed + world + offset, texture_dir)
            texture.GetAttribute("inputs:file").Set(Sdf.AssetPath(str(colour)))
            stage.GetPrimAtPath(path + "/NormalGL").GetAttribute("inputs:file").Set(
                Sdf.AssetPath(str(colour).replace("_Color.jpg", "_NormalGL.jpg"))
            )
            _wood_variation(stage, root, seed + world + offset, material)
        rng = np.random.default_rng(seed + world)
        key = stage.GetPrimAtPath(root + "/Key")
        key.GetAttribute("inputs:intensity").Set(float(rng.uniform(850, 1400)))

"""Derived tabletop USD from immutable CC0 assets (docs/03-assets §8)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from sensetwin.assets.cache import cache_root
from sensetwin.assets.manifest import get_spec
from sensetwin.assets.registry import require
from sensetwin.sim.deps.stage_decor import _box, _material

MODELS = ("wooden_bowl_01", "multi_cleaner_bottle", "plastic_bottle_gallon",
          "seeding_tray_01", "plastic_thermos", "dustpan")
MATERIALS = ("Wood050", "Wood051", "Metal034", "Metal012",
             "Plastic010", "Plastic013A", "Tiles074", "Tiles051")
LIGHT_DIRECTIONS = ((-1., 1., -1.8), (.8, -.6, -1.5))


def _maps(name, directory):
    require("tabletop_" + name, what="tabletop material")
    archive = cache_root() / ("tabletop_" + name) / (name + "_2K-JPG.zip")
    found = {}
    with ZipFile(archive) as source:
        members = source.namelist()
        for channel in ("Color", "NormalGL", "Roughness", "Metalness"):
            suffix = "_" + channel + ".jpg"
            matches = [n for n in members if n.endswith(suffix)]
            if not matches:
                if channel in ("Color", "Roughness"):
                    raise ValueError(f"{name} lacks required PBR {channel}")
                continue
            if len(matches) != 1:
                raise ValueError(f"{name} has ambiguous {channel} maps")
            path = directory / Path(matches[0]).name
            if not path.exists():
                path.write_bytes(source.read(matches[0]))
            found[channel] = path
    return found


def _pbr_material(stage, path, name, directory):
    maps = _maps(name, directory)
    mat = _material(stage, path, (1, 1, 1), image=maps["Color"])
    shader = UsdShade.Shader(stage.GetPrimAtPath(path + "/Surface"))
    uv = UsdShade.Shader(stage.GetPrimAtPath(path + "/UVTransform"))
    for channel, target in (("Roughness", "roughness"), ("Metalness", "metallic")):
        if channel not in maps:
            continue
        texture = UsdShade.Shader.Define(stage, path + "/" + channel)
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(maps[channel]))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        shader.CreateInput(target, Sdf.ValueTypeNames.Float).ConnectToSource(texture.ConnectableAPI(), "r")
    if "NormalGL" in maps:
        normal = UsdShade.Shader.Define(stage, path + "/Normal")
        normal.CreateIdAttr("UsdUVTexture")
        normal.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(maps["NormalGL"]))
        normal.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        normal.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal.ConnectableAPI(), "rgb")
    return mat


def _collider(stage, name, centre, size, material):
    box = _box(stage, "/Collection/Colliders/" + name, centre, size, material)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    box.CreateVisibilityAttr("invisible")
    return box


def tabletop_stage(seed: int) -> Path:
    """Build deterministic metre/Z-up scenery; maps never alter collision physics."""
    directory = cache_root() / "models" / "tabletop"
    directory.mkdir(parents=True, exist_ok=True)
    payload = Path(__file__).read_bytes()
    for name in (*MODELS, *MATERIALS):
        payload += repr(get_spec("tabletop_" + name)).encode()
    digest = hashlib.sha256(payload).hexdigest()[:12]
    destination = directory / f"tabletop-{digest}-{int(seed)}.usda"
    if destination.is_file():
        return destination
    rng = np.random.default_rng(seed)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    base = UsdGeom.Xform.Define(stage, "/Collection")
    stage.SetDefaultPrim(base.GetPrim())
    materials = {name: _pbr_material(stage, "/Collection/Materials/" + name, name, directory)
                 for name in MATERIALS}
    # A geometric floor and back wall contribute the same surfaces to RGB and depth.
    _box(stage, "/Collection/Room/Floor", (.5, .9, -.86), (4., 4., .03), materials["Tiles051"])
    _box(stage, "/Collection/Room/BackWall", (.5, 2.5, .7), (4., .05, 3.15), materials["Plastic010"])
    # Background bench sits behind the manipulation surface, without overlapping it.
    wood = materials[MATERIALS[int(rng.integers(2))]]
    steel = materials["Metal012"]
    top = _box(stage, "/Collection/Bench/Top", (.5, .94, -.035), (1.8, 1.05, .07), wood)
    _collider(stage, "BenchTop", (.5, .94, -.035), (1.8, 1.05, .07), steel)
    for index, (x, y) in enumerate(((-.30, .48), (-.30, 1.39), (1.30, .48), (1.30, 1.39))):
        leg = _box(stage, f"/Collection/Bench/Leg{index}", (x, y, -.43), (.055, .055, .79), steel)
        _collider(stage, f"Leg{index}", (x, y, -.43), (.055, .055, .79), steel)
    for index, name in enumerate(MODELS):
        require("tabletop_" + name, what="tabletop prop")
        spec = get_spec("tabletop_" + name)
        source = cache_root() / spec.name / spec.root_layers[0]
        upstream = Usd.Stage.Open(str(source))
        if UsdGeom.GetStageUpAxis(upstream) != "Z" or UsdGeom.GetStageMetersPerUnit(upstream) != 1:
            raise ValueError(f"{name} must be explicitly normalized to metres/Z-up")
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(
            upstream.GetPseudoRoot()).ComputeAlignedBox()
        lower, upper = np.array(bounds.GetMin()), np.array(bounds.GetMax())
        if not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
            raise ValueError(f"{name} has invalid bounds")
        x, y = (-.12, .50, 1.10)[index % 3], (.70, 1.18)[index // 3]
        holder = UsdGeom.Xform.Define(stage, "/Collection/Props/" + name)
        holder.AddTranslateOp().Set(Gf.Vec3d(x, y, -float(lower[2])))
        asset = UsdGeom.Xform.Define(stage, str(holder.GetPath()) + "/Source")
        asset.GetPrim().GetReferences().AddReference(str(source.resolve()))
        centre = (lower + upper) / 2
        _collider(stage, name, (x + centre[0], y + centre[1], centre[2] - lower[2]),
                  tuple(upper - lower), steel)
        # Full source visual geometry, separate conservative static collision boxes.
        for prim in Usd.PrimRange(asset.GetPrim()):
            # Some upstream USD layers contain the publisher's absolute staging paths.
            # Rebind only declared sibling payloads in this derived layer.
            for attribute in prim.GetAttributes():
                value = attribute.Get()
                if isinstance(value, Sdf.AssetPath) and value.path:
                    candidate = source.parent / "textures" / Path(value.path).name
                    if candidate.is_file():
                        attribute.Set(Sdf.AssetPath(str(candidate.resolve())))
                    elif not value.resolvedPath or not Path(value.resolvedPath).is_file():
                        raise ValueError(f"{name} has an unresolved asset reference: {value.path}")
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"{name} unexpectedly declares its own collision physics")
    for index, name in enumerate(MATERIALS):
        x = -.25 + index * .215
        _box(stage, "/Collection/Swatches/" + name, (x, .47, .015), (.18, .17, .025), materials[name])
    stage.GetRootLayer().Export(str(destination))
    return destination


def collection_metadata():
    return {"source_units": "metres", "up_axis": "Z", "models": list(MODELS),
            "materials": list(MATERIALS), "collision": "static bounding boxes; not cavity-accurate",
            "visual": "source USD meshes", "appearance_seed_scope": "run",
            "acoustics": "not assigned by appearance", "lights": LIGHT_DIRECTIONS}

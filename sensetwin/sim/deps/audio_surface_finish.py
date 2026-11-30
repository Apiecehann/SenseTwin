"""Rest-space fabric finish and smooth particle normals (tasks §22)."""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.stage_decor import _material


def surface_normals(points, triangles):
    points = np.asarray(points, dtype=np.float32)
    face = points[triangles]
    normals = np.zeros_like(points)
    cross = np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0])
    for i in range(3):
        np.add.at(normals, triangles[:, i], cross)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def finish_surface(mesh, points, style):
    stage, path = mesh.GetPrim().GetStage(), str(mesh.GetPath()) + 'Material'
    fabric = style.startswith('sheet_') or style in ('peel', 'tear')
    if fabric:
        from PIL import Image
        directory = cache_root() / 'models/audio-materials'
        directory.mkdir(parents=True, exist_ok=True)
        pattern = directory / 'ProceduralWeave.png'
        if not pattern.exists():
            y, x = np.mgrid[:64, :64]
            warp = 0.78 + 0.18 * np.cos(x * np.pi / 4)**2
            weft = 0.78 + 0.18 * np.cos(y * np.pi / 4)**2
            shade = np.where(((x // 8 + y // 8) % 2) == 0, warp, weft)
            Image.fromarray(np.uint8(np.clip(shade[..., None]*np.ones(3)*255, 0, 255))).save(pattern)
        mat = _material(stage, path, (.76, .69, .55), .84, image=pattern)
        uv = np.asarray(points)[:, :2] / .025
        UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            'st', Sdf.ValueTypeNames.TexCoord2fArray, 'vertex').Set(uv)
    else:
        colour, roughness = ((.06, .38, .48), .68)
        if style == 'latch':
            colour, roughness = (.72, .19, .055), .36
        if style == 'liquid':
            colour, roughness = (.025, .23, .46), .15
        mat = _material(stage, path, colour, roughness)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

"""Matched wooden cube and glazed disc assets (tasks section 19)."""

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.audio_tap_assets import body_asset, new_stage, surface_mesh, write
from sensetwin.sim.deps.stage_decor import _material
from sensetwin.envs.audio_physical.place_geometry import cube_mesh, disc_mesh, CUBE_DENSITY, DISC_DENSITY
from sensetwin.envs.audio_physical.tap_geometry import mass_properties


def build_assets():
    directory = cache_root() / "models/audio-place"
    directory.mkdir(parents=True, exist_ok=True)
    cube = cube_mesh()
    cube_path = body_asset("Cube", cube, mass_properties(*cube, CUBE_DENSITY), "Wood001", directory)
    disc = disc_mesh()
    stage, root = new_stage("Plate")
    mass, centre, inertia = mass_properties(*disc, DISC_DENSITY)
    api = UsdPhysics.MassAPI.Apply(root)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*centre))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.diag(inertia)))
    mesh = surface_mesh(stage, "/Plate/surface", disc, "Ceramic")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    ivory = _material(stage, "/Plate/Ivory", (0.82, 0.79, 0.70), 0.22, 0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(ivory)
    # A decorative ring on the existing top plane; not a raised physical rim.
    ring = UsdGeom.Mesh.Define(stage, "/Plate/GlazeBand")
    angle = np.arange(96) * 2 * np.pi / 96
    points = [(r * np.cos(t), r * np.sin(t), 0.00401)
              for r in (0.0535, 0.0555) for t in angle]
    faces = [(i, i + 96, (i + 1) % 96 + 96, (i + 1) % 96) for i in range(96)]
    ring.CreatePointsAttr(points)
    ring.CreateFaceVertexCountsAttr([4] * 96)
    ring.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
    ring.CreateSubdivisionSchemeAttr("none")
    ring.CreateDoubleSidedAttr(True)
    blue = _material(stage, "/Plate/BlueGlaze", (0.035, 0.095, 0.15), 0.20, 0.0)
    UsdShade.MaterialBindingAPI.Apply(ring.GetPrim()).Bind(blue)
    return cube_path, write(stage, directory / "Plate.usda")

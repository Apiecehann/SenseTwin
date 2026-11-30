"""Visual machining details; original collision shapes stay intact (tasks §22)."""

import numpy as np
from pxr import Gf, UsdGeom, UsdShade
from sensetwin.sim.deps.audio_tap_assets import surface_mesh
from sensetwin.envs.audio_physical.tap_geometry import bevelled_box


def box_surface(prim, material, surface):
    """Replace only a box's visible skin, preserving its parent/body transform."""
    stage = prim.GetStage()
    if prim.IsA(UsdGeom.Cube):
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        bounds = np.array([[-size / 2] * 3, [size / 2] * 3])
    elif prim.IsA(UsdGeom.Mesh):
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        if not len(points) or any(len(np.unique(points[:, i])) != 2 for i in range(3)):
            return None
        bounds = np.array([points.min(0), points.max(0)])
    else:
        return None
    transform = UsdGeom.Xformable(prim).GetLocalTransformation()
    scale = np.linalg.norm(np.asarray(transform)[:3, :3], axis=1)
    if np.any(scale <= 0):
        raise ValueError(f"invalid box scale: {prim.GetPath()}")
    size = (bounds[1] - bounds[0]) * scale
    bevel = min(0.0008, float(size.min()) / 5)
    points, faces = bevelled_box(tuple(size), bevel)
    path = str(prim.GetPath()) + "_finish"
    mesh = surface_mesh(stage, path, (points, faces), surface)
    unscale = Gf.Matrix4d().SetScale(Gf.Vec3d(*(1 / scale)))
    center = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*bounds.mean(0)))
    mesh.AddTransformOp().Set(unscale * center * transform)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdGeom.Imageable(prim).MakeInvisible()
    return mesh


def fastener(stage, path, center, material, dark, radius=0.003):
    from sensetwin.sim.deps.stage_furniture import _cylinder
    head = _cylinder(stage, path, radius, 0.0012, segments=24)
    head.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdShade.MaterialBindingAPI.Apply(head.GetPrim()).Bind(material)
    socket = _cylinder(stage, path + "_socket", radius * 0.47, 0.00015, segments=6)
    socket.AddTranslateOp().Set(Gf.Vec3d(center[0], center[1], center[2] + 0.00068))
    UsdShade.MaterialBindingAPI.Apply(socket.GetPrim()).Bind(dark)


def vessel_shell(stage, root, half_width, material, rim_material):
    """Connected open square vessel; original five-box collider is unchanged."""
    # Inner walls and floor coincide with the original vessel. Only the outside
    # corners receive a 0.6 mm chamfer; the mouth is never capped.
    inner, outer = half_width - 0.003, half_width + 0.003
    def ring(radius, bevel, z):
        return [(radius-bevel, radius, z), (-radius+bevel, radius, z),
                (-radius, radius-bevel, z), (-radius, -radius+bevel, z),
                (-radius+bevel, -radius, z), (radius-bevel, -radius, z),
                (radius, -radius+bevel, z), (radius, radius-bevel, z)]
    points = np.array(ring(outer, .0006, -.043) + ring(outer, .0006, .040)
                      + ring(inner, .00001, .040) + ring(inner, .00001, -.037), dtype=float)
    faces = []
    for start, end in ((0, 8), (8, 16), (16, 24)):
        for i in range(8):
            j = (i + 1) % 8
            faces.extend(((start+i, start+j, end+j), (start+i, end+j, end+i)))
    points = np.vstack((points, (0, 0, -.037), (0, 0, -.043)))
    for i in range(8):
        j = (i + 1) % 8
        faces.extend(((32, 24+i, 24+j), (33, j, i)))
    mesh = surface_mesh(stage, root + "/VesselFinish", (points, np.array(faces)), "Metal027")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    for name in ("base", "left", "right", "front", "back"):
        prim = stage.GetPrimAtPath(root + "/" + name)
        if not prim:
            raise ValueError(f"missing original vessel wall: {root}/{name}")
        UsdGeom.Imageable(prim).MakeInvisible()
    # A narrow polished lip visually joins the wall tops without closing them.
    for i, (pos, dims) in enumerate((
        ((0, outer-.001, .0401), (2*outer-.0012, .002, .0003)),
        ((0, -outer+.001, .0401), (2*outer-.0012, .002, .0003)),
        ((outer-.001, 0, .0401), (.002, 2*outer-.0012, .0003)),
        ((-outer+.001, 0, .0401), (.002, 2*outer-.0012, .0003)),
    )):
        rim = surface_mesh(stage, root + f"/Rim_{i}", bevelled_box(dims, .00005), "Metal027")
        rim.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdShade.MaterialBindingAPI.Apply(rim.GetPrim()).Bind(rim_material)
    # Embossed graduations on the outer wall leave the inside collider intact.
    if half_width < .04:
        for i in range(5):
            tick = surface_mesh(stage, root + f'/Graduation_{i}',
                                bevelled_box((.014 if i % 2 == 0 else .008, .00010, .0007), .00002), 'Paint')
            tick.AddTranslateOp().Set(Gf.Vec3d(0, -outer-.00006, -.027+i*.012))
            UsdShade.MaterialBindingAPI.Apply(tick.GetPrim()).Bind(rim_material)


def sphere_mark(stage, prim, material):
    """A painted equatorial strip makes rigid sphere rotation visible."""
    radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()) * 1.0004
    points, faces = [], []
    for z in (-0.002, 0.002):
        r = np.sqrt(radius * radius - z * z)
        points.extend((r*np.cos(a), r*np.sin(a), z) for a in np.linspace(0, 2*np.pi, 65)[:-1])
    for i in range(64):
        j = (i + 1) % 64
        faces.extend(((i, j, 64+j), (i, 64+j, 64+i)))
    mesh = surface_mesh(stage, str(prim.GetPath()) + "_stripe", (np.array(points), np.array(faces)), "Paint")
    mesh.AddTransformOp().Set(UsdGeom.Xformable(prim).GetLocalTransformation())
    mesh.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

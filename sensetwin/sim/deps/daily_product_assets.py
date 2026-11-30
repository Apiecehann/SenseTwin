"""Physical counterparts of the approved daily-task product meshes (tasks §52)."""
import json
import math
from functools import lru_cache

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from sensetwin.assets.cache import cache_root
from sensetwin.sim.deps.audio_tap_assets import new_stage, write


def product_dir():
    return cache_root() / 'models/daily-manipulation/products'


@lru_cache(maxsize=8)
def mug_geometry(variant):
    directory = product_dir()
    if variant == 'white':
        info = dict(height=.084, radius=.036, tube=.00384, file='mug.usdc')
        stride = 160
    else:
        info = json.loads((directory/'mugs.json').read_text())[variant]
        stride = 193
    stage = Usd.Stage.Open(str(directory/info['file']))
    points = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath('/Asset/Body')).GetPointsAttr().Get())
    profile = points[::stride][:, [0, 2]]
    outer = profile[:int(np.argmax(profile[:, 1]))+1]
    # Sample the actual approved mesh's radial profile, preserving the widest rim.
    z = np.linspace(.0045, info['height']-.001, 10)
    radii = np.interp(z, outer[:, 1], outer[:, 0])
    handle = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath('/Asset/Handle')).GetPointsAttr().Get())
    curve = handle.reshape(-1, 32, 3).mean(axis=1)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    sample = np.linspace(0, arc[-1], 33)
    curve = np.column_stack([np.interp(sample, arc, curve[:, k]) for k in range(3)])
    if 'handle_aperture_center' not in info:
        # The original white handle uses the same physical aperture search as the variants.
        candidates = np.array([(x, z0) for x in np.linspace(.038, .060, 90)
                               for z0 in np.linspace(.028, .064, 90)])
        d = np.linalg.norm(candidates[:, None, :]-curve[:, [0, 2]][None], axis=2).min(axis=1)-info['tube']
        wall = np.interp(candidates[:, 1], outer[:, 1], outer[:, 0])
        clearance = np.minimum(d, candidates[:, 0]-wall)
        centre = candidates[np.argmax(clearance)]
        info['handle_aperture_center'] = [float(centre[0]), 0., float(centre[1])]
    curve[:, 2] -= info['height']/2
    centre = np.asarray(info['handle_aperture_center'])-np.array([0, 0, info['height']/2])
    return {**info, 'profile_z': z-info['height']/2, 'profile_r': radii,
            'handle_curve': curve, 'aperture': centre}


def peg_geometry():
    result = []
    for level, z in enumerate((.115, .220, .325)):
        for side in (-1, 1):
            direction = np.eye(3)[level % 2]*side
            result.append((direction*.007+[0, 0, z], direction*.075+[0, 0, z+.035]))
    return np.asarray(result)


def collision(shape):
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdGeom.Imageable(shape.GetPrim()).CreateVisibilityAttr('invisible')
    return shape


def cylinder(stage, path, radius, height, position):
    ob = UsdGeom.Cylinder.Define(stage, path)
    ob.CreateRadiusAttr(float(radius)); ob.CreateHeightAttr(float(height))
    ob.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    return collision(ob)


def capsule(stage, path, a, b, radius):
    a, b = np.asarray(a), np.asarray(b)
    ob = UsdGeom.Capsule.Define(stage, path)
    ob.CreateRadiusAttr(float(radius)); ob.CreateHeightAttr(float(np.linalg.norm(b-a)))
    ob.AddTranslateOp().Set(Gf.Vec3d(*map(float, (a+b)/2)))
    q = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*map(float, b-a))).GetQuat()
    ob.AddOrientOp().Set(Gf.Quatf(q))
    return collision(ob)


def hull(stage, path, points):
    points = np.asarray(points, float)
    faces = ConvexHull(points).simplices
    normals = np.cross(points[faces[:, 1]]-points[faces[:, 0]], points[faces[:, 2]]-points[faces[:, 0]])
    inward = (normals*(points[faces].mean(axis=1)-points.mean(axis=0))).sum(axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    ob = UsdGeom.Mesh.Define(stage, path)
    ob.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    ob.CreateFaceVertexCountsAttr([3]*len(faces)); ob.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    ob.CreateSubdivisionSchemeAttr('none')
    collision(ob)
    UsdPhysics.MeshCollisionAPI.Apply(ob.GetPrim()).CreateApproximationAttr('convexHull')
    return ob


def reference(stage, root, filename, dz=0):
    # Parent offset avoids composing a translation before the source asset's own scale.
    parent = UsdGeom.Xform.Define(stage, f'/{root}/Product')
    parent.AddTranslateOp().Set(Gf.Vec3d(0, 0, dz))
    UsdGeom.Xform.Define(stage, f'/{root}/Product/Visual').GetPrim().GetReferences().AddReference(str(product_dir()/filename))


def build_product(kind, variant='white', mass_multiplier=1.):
    root = 'AudioSpecimen' if kind in ('mug', 'block') else 'AudioSupport'
    stage, prim = new_stage(root)
    mass = .18 if kind == 'mug' else .12
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass*mass_multiplier)
    prim.SetCustomDataByKey('preserve_authored_product', True)
    if kind in ('rack', 'plate'):
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    if kind == 'mug':
        info = mug_geometry(variant); h = info['height']
        reference(stage, root, info['file'], -h/2)
        cylinder(stage, f'/{root}/bottom', info['profile_r'][0], .0045, (0, 0, -h/2+.00225))
        # Separate annular sectors preserve the real hole, rather than convexifying the whole cup.
        for i in range(24):
            angles = np.linspace(i*2*math.pi/24, (i+1)*2*math.pi/24, 3)
            points = [[r*math.cos(a), r*math.sin(a), z] for a in angles
                      for z, outer in zip(info['profile_z'], info['profile_r'])
                      for r in (outer, max(.005, outer-.0031))]
            hull(stage, f'/{root}/wall_{i}', points)
        for i, (a, b) in enumerate(zip(info['handle_curve'][:-1], info['handle_curve'][1:])):
            capsule(stage, f'/{root}/handle_{i}', a, b, info['tube'])
    elif kind == 'rack':
        reference(stage, root, 'rack.usdc')
        cylinder(stage, f'/{root}/base', .085, .018, (0, 0, .009))
        cylinder(stage, f'/{root}/post', .0105, .377, (0, 0, .2065))
        for i, (a, b) in enumerate(peg_geometry()):
            capsule(stage, f'/{root}/peg_{i}_shaft', a, b, .0047)
            ball = UsdGeom.Sphere.Define(stage, f'/{root}/peg_{i}_tip')
            ball.CreateRadiusAttr(.0055); ball.AddTranslateOp().Set(Gf.Vec3d(*map(float, b)))
            collision(ball)
    elif kind == 'block':
        reference(stage, root, 'block.usdc')
        box = UsdGeom.Cube.Define(stage, f'/{root}/body'); box.CreateSizeAttr(.06)
        collision(box)
        # Raised question marks occupy the grasp surfaces; match the visible relief envelope.
        for axis in (0, 1):
            for side in (-1, 1):
                pos = np.zeros(3); pos[axis] = side*.030675
                size = np.array([.042, .042, .042]); size[axis] = .00135
                ob = UsdGeom.Cube.Define(stage, f'/{root}/relief_{axis}_{side+1}')
                ob.CreateSizeAttr(1.); ob.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
                ob.AddScaleOp().Set(Gf.Vec3f(*map(float, size))); collision(ob)
    elif kind == 'plate':
        reference(stage, root, f'plate-{variant}.usdc')
        scale_z = .75 if variant.startswith('rings-') else 1.
        cylinder(stage, f'/{root}/well', .0576, .0032*scale_z, (0, 0, .0016*scale_z))
        profile = np.array([[.0576, .0032], [.0616, .0048], [.068, .0112], [.084, .0192], [.088, .0192]])
        profile[:, 1] *= scale_z
        for i in range(32):
            angles = [i*2*math.pi/32, (i+1)*2*math.pi/32]
            for j in range(len(profile)-1):
                points = [[r*math.cos(a), r*math.sin(a), z-d] for a in angles
                          for r, z in profile[j:j+2] for d in (0, .0024*scale_z)]
                hull(stage, f'/{root}/rim_{i}_{j}', points)
    else:
        raise ValueError(kind)
    directory = cache_root()/'models/daily-manipulation'
    directory.mkdir(parents=True, exist_ok=True)
    return write(stage, directory/f'{kind}-{variant}-{float(mass_multiplier).hex()}.usda')

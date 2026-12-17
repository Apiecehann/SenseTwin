"""Extract acoustic body geometry from authored physics colliders."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ColliderGeometry:
    """One body's collider bounds in recorder-body coordinates."""
    dimensions_m: tuple[float, float, float]
    offset_m: tuple[float, float, float]
    mass_kg: float
    exact: bool
    source: str


def robot_collider_geometry(env, body_members):
    """Read each robot body's USD collider union and measured mass."""
    robot = env.scene["robot"]
    usd_path = _robot_usd_path(robot)
    if not usd_path:
        raise RuntimeError(
            "robot acoustic geometry requires cfg.spawn.usd_path "
            "or legacy cfg.usd_path")
    counts = {}
    boxes = {}
    bounds = usd_collider_bounds(usd_path, body_members, counts, boxes)
    masses = tensor_values(robot.data.body_mass.torch).reshape(env.num_envs, -1)
    indices = _body_mass_indices(robot)
    return {
        member: _geometry(bounds[member], float(masses[0, indices[body]]),
                          f"usd_collider:{usd_path}",
                          exact=counts[member] == 1 and boxes[member] == 1)
        for member, body in body_members.items()
    }


def _body_mass_indices(robot):
    names = tuple(robot.data.body_names)
    return {name: index for index, name in enumerate(names)}


def _robot_usd_path(robot):
    spawn = getattr(robot.cfg, "spawn", None)
    return (getattr(spawn, "usd_path", None)
            or getattr(robot.cfg, "usd_path", None))


def usd_collider_bounds(usd_path, body_members, counts=None, boxes=None):
    """Collect collision primitives once and assign them to body ancestors."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"cannot open robot collider USD: {usd_path}")
    return stage_collider_bounds(stage, body_members, counts, boxes)


def stage_collider_bounds(stage, body_members, counts=None, boxes=None):
    """Read collider bounds from an already composed USD stage."""
    bodies = {name: member for member, name in body_members.items()}
    found = {}
    for owner, points, is_box in _colliders(stage, bodies):
        _append_collider(found, counts, boxes, owner, points, is_box)
    missing = set(body_members) - set(found)
    if missing:
        raise RuntimeError(f"robot bodies have no collider geometry: {missing}")
    return {member: _union_points(points)
            for member, points in found.items()}


def _append_collider(found, counts, boxes, owner, points, is_box):
    found.setdefault(owner, []).append(points)
    if counts is not None:
        counts[owner] = counts.get(owner, 0) + 1
    if boxes is not None:
        boxes[owner] = boxes.get(owner, 0) + int(is_box)


def _colliders(stage, bodies):
    from pxr import UsdGeom, UsdPhysics

    for prim in stage.Traverse():
        item = _collision_points(prim, bodies, UsdPhysics.CollisionAPI)
        if item is not None:
            owner, points = item
            yield owner, points, prim.IsA(UsdGeom.Cube)


def _collision_points(prim, bodies, collision_api):
    owner = _body_owner(prim, bodies)
    if owner is None or not prim.HasAPI(collision_api):
        return None
    points = _collider_points(prim)
    if points is None:
        return None
    return owner, _local_points(prim, bodies, points)


def _body_owner(prim, bodies):
    current = prim
    while current and not current.IsPseudoRoot():
        if current.GetName() in bodies:
            return bodies[current.GetName()]
        current = current.GetParent()
    return None


def _collider_points(prim):
    from pxr import UsdGeom

    handlers = {
        UsdGeom.Cube: _cube_points,
        UsdGeom.Sphere: _sphere_points,
        UsdGeom.Capsule: _capsule_points,
        UsdGeom.Mesh: _mesh_points,
    }
    for schema, handler in handlers.items():
        if prim.IsA(schema):
            return handler(prim)
    return None


def _cube_points(prim):
    from pxr import UsdGeom

    size = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2.0
    return _box_corners((size, size, size))


def _sphere_points(prim):
    from pxr import UsdGeom

    radius = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
    return _box_corners((radius, radius, radius))


def _capsule_points(prim):
    from pxr import UsdGeom

    capsule = UsdGeom.Capsule(prim)
    radius = float(capsule.GetRadiusAttr().Get())
    half_height = float(capsule.GetHeightAttr().Get()) / 2.0
    return _box_corners((radius, radius, radius + half_height))


def _mesh_points(prim):
    from pxr import UsdGeom

    points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
    return tuple(points) if points else None


def _local_points(prim, bodies, points):
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    world = cache.GetLocalToWorldTransform(prim)
    body = prim
    while body.GetName() not in bodies:
        body = body.GetParent()
    local = world * cache.GetLocalToWorldTransform(body).GetInverse()
    return tuple(tuple(local.Transform(point)) for point in points)


def _box_corners(half):
    return tuple((x * half[0], y * half[1], z * half[2])
                 for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))


def _union_points(points):
    rows = tuple(point for collider in points for point in collider)
    low = tuple(min(point[axis] for point in rows) for axis in range(3))
    high = tuple(max(point[axis] for point in rows) for axis in range(3))
    return low, high


def _geometry(bounds, mass, source, exact=True):
    low, high = bounds
    dims = tuple(b - a for a, b in zip(low, high))
    if any(not math.isfinite(value) or value <= 0 for value in dims):
        raise RuntimeError("robot collider has invalid acoustic dimensions")
    if not math.isfinite(mass) or mass <= 0:
        raise RuntimeError("robot collider has invalid measured body mass")
    offset = tuple((a + b) / 2.0 for a, b in zip(low, high))
    exact = exact and all(abs(value) < 1e-9 for value in offset)
    return ColliderGeometry(dims, offset, mass, exact, source)


def geometry_from_descriptors(descriptors, mass_kg, source="newton_collider"):
    """Validate Newton box descriptors without inventing mesh geometry."""
    rows = tuple(descriptors)
    if not rows:
        raise ValueError("collider descriptors cannot be empty")
    corners = tuple(_descriptor_corners(row) for row in rows)
    result = _geometry(_union_points(corners), mass_kg, source)
    if len(rows) == 1:
        return result
    from dataclasses import replace
    return replace(result, exact=False)


def _descriptor_corners(descriptor):
    half = descriptor.get("half_extents")
    if half is None:
        raise ValueError(
            "automatic acoustics supports box descriptors only")
    offset = descriptor.get("position", (0.0, 0.0, 0.0))
    points = _box_corners(tuple(float(value) for value in half))
    return tuple(tuple(p[i] + offset[i] for i in range(3)) for p in points)


def tensor_values(value):
    """Detach a tensor and return a float64 NumPy value."""
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def rotation(quaternion_wxyz):
    """Convert a world-frame wxyz quaternion to a rotation matrix."""
    import numpy as np

    norm = float(np.linalg.norm(quaternion_wxyz))
    x, y, z, w = np.asarray(quaternion_wxyz, dtype=float) / norm
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
          2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
          2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w),
          1 - 2 * (x * x + y * y)),
    )


def robot_pose(env, body_name):
    """Read one robot link pose from the first acceptance world."""
    data = env.scene["robot"].data
    index = list(data.body_names).index(body_name)
    return tensor_values(data.body_link_pose_w.torch[0, index])

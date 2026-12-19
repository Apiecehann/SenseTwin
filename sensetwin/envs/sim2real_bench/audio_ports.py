"""Locate A04 contact points in the two physical body frames."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .collector_entities import array_values


def collider_inputs(observer):
    """Record the numeric Newton colliders in the resolved task pair."""
    if "blade_plate" not in observer.specs:
        return []
    model = observer.model
    kinds = array_values(model.shape_type)
    scales = array_values(model.shape_scale)
    local = array_values(model.shape_transform)
    blade, plate = observer.specs["blade_plate"]
    return [dict(shape=i, kind=int(kinds[i]), scale=scales[i].tolist(),
                 transform=local[i].tolist())
            for i in sorted(set(blade).union(plate))]


@dataclass(frozen=True)
class Surface:
    shape: int
    body: int
    name: str
    material: str
    scale: tuple
    transform: tuple


@dataclass(frozen=True)
class Port:
    surface: Surface
    owner: tuple[int, int]
    body_pose_xyzw: tuple
    point_body_m: tuple
    point_shape_m: tuple


@dataclass(frozen=True)
class Contact:
    step: int
    point: object
    ports: tuple[Port, Port]


def _matches(row, kind, scale, center):
    # USD translations round through single-precision world transforms.
    return all((
        row["kind"] == kind,
        np.allclose(row["scale"], scale, rtol=1e-6, atol=0),
        np.allclose(row["transform"], (*center, 0, 0, 0, 1),
                    rtol=0, atol=np.finfo(np.float32).eps),
    ))


def _surface(model, rows, group, name, material, *geometry):
    matches = [r for r in rows if r["shape"] in group
               and _matches(r, *geometry)]
    if len(matches) != 1:
        raise ValueError(f"missing or ambiguous A04 geometry for {name}")
    row, = matches
    shape = row["shape"]
    body = model["shape_body"][shape]
    if shape < 0 or body < 0:
        raise ValueError("invalid A04 shape or body")
    return Surface(shape, body, name, material, tuple(row["scale"]),
                   tuple(row["transform"]))


def surfaces(header):
    """Match the authored source floor and both tines in one A04 preview."""
    from newton import GeoType
    from .aud04_assets import BLADE_Z_OFFSET, TASK_ID
    from .tac_01_fragile_chip import PLATE_FLOOR_Z

    if header["task"] != TASK_ID or not header.get("colliders"):
        raise ValueError("missing A04 geometry, recapture required")
    blade, plate = header["specs"]["blade_plate"]
    model = header["observer_model"]
    rows = header["colliders"]
    half = PLATE_FLOOR_Z / 2
    floor = _surface(model, rows, plate, "floor", "stoneware",
                     GeoType.CYLINDER, (.0875, half, 0), (0, 0, half))
    left, right = (
        _surface(model, rows, blade, name, "stainless_steel",
                 GeoType.BOX, (.017, .008, .00023),
                 (.127, y, BLADE_Z_OFFSET + .00023))
        for name, y in (("left_tine", .024), ("right_tine", -.024)))
    if left.body != right.body or floor.body == left.body:
        raise ValueError("inconsistent A04 body ownership")
    return {s.shape: s for s in (floor, left, right)}


def _local(pose, point):
    rotation = Rotation.from_quat(pose[3:])
    return tuple(rotation.inv().apply(np.subtract(point, pose[:3])))


def _port(registry, poses, world, shape, body, position):
    surface = registry.get(shape)
    if surface is None or body != surface.body:
        raise ValueError(f"unsupported A04 collider {shape} on body {body}")
    if body not in poses:
        raise ValueError(f"missing A04 solver pose for body {body}")
    pose = tuple(map(float, poses[body]))
    local = _local(pose, position)
    return Port(surface, (world, body), pose, local,
                _local(surface.transform, local))


def _contact(registry, step, point, data, poses):
    position = data["point_world_m"][point.ordinal]
    ports = tuple(_port(registry, poses, point.world, s, b, position)
                  for s, b in zip(point.shapes, point.bodies, strict=True))
    if ports[0].owner == ports[1].owner:
        raise ValueError("self contact in A04 source pair")
    return Contact(step.substep_index, point, ports)


def contacts(header, binding):
    """Locate every loaded blade point in a validated Bench increment."""
    registry = surfaces(header)
    data = binding.contact_points()
    if "body_pose_pre" not in data:
        raise ValueError("missing A04 step poses, recapture required")
    loaded = np.any(data["force_on_body0_world_n"] != 0, axis=1)
    loaded |= np.any(data["torque_on_body0_contact_nm"] != 0, axis=1)
    for step, frame in zip(binding.clock, data["body_pose_pre"], strict=True):
        poses = dict(zip(data["pose_body"], frame, strict=True))
        yield from _blade_contacts(registry, step, data, poses, loaded)


def _blade_contacts(registry, step, data, poses, loaded):
    for point in step.points:
        source = getattr(point.owner, "source_id", None)
        if source == "blade_plate" and loaded[point.ordinal]:
            yield _contact(registry, step, point, data, poses)

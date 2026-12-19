"""Rigid A03 inventories. See docs/envs/sim2real_bench/aud03.md."""

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from pxr import Sdf, UsdPhysics
from scipy.spatial.transform import Rotation

from .aud01_props import export, tea_jar
from .mesh_kit import MeshAsset
from .task_kit import obj_pos, obj_quat_xyzw, rigid_cfg


RADIUS = 0.0275
HEIGHT = 0.092
FLOOR = 0.006
LID = 0.005
WALL = 0.0038
SIDES = 14
DEFAULT = (1, 2, 0)
LOAD = 5 * 0.004
ORIGIN = (0., 0., 0.)


@dataclass(frozen=True)
class Fill:
    name: str
    offsets: tuple
    radius: float


def _bead(k):
    angle = math.tau * k / 5
    return (0.012 * math.cos(angle), 0.012 * math.sin(angle), 0.013)


# Indexed by the episode's existing empty, sand and beads class ids.
SAND = tuple(product((-0.009, 0., 0.009), repeat=2))
LAYERS = (0.011, 0.020, 0.029)
FILLS = (
    Fill("empty", (), 0.),
    Fill("sand", tuple((*p, z) for p, z in product(SAND, LAYERS)),
         (3 * LOAD / (27 * 4 * math.pi * 2600)) ** (1 / 3)),
    Fill("beads", tuple(map(_bead, range(5))), 0.0055),
)


@lru_cache(None)
def shell():
    asset = MeshAsset("OpaqueTin")
    source = Sdf.Layer.FindOrOpen(tea_jar(True))
    asset.stage.GetRootLayer().TransferContent(source)
    asset.stage.RemovePrim("/OpaqueTin/Collision/sealed_outer")
    asset.set_friction(1.05, 0.89, 0.015)
    asset.add_col_hollow_wedges(
        "wall", HEIGHT / 2, RADIUS, RADIUS, HEIGHT,
        wall=WALL, segments=SIDES, bottom_thickness=FLOOR,
    )
    asset.add_col_cylinder("lid", (0, 0, HEIGHT - LID / 2), RADIUS, LID)
    return export(asset)


@lru_cache(None)
def particle(fill):
    asset = MeshAsset(fill.name, mass_kg=LOAD / len(fill.offsets))
    if fill.name == "beads":
        asset.set_friction(0.15, 0.12, 0.45)
    else:
        # Mineral stone prior. No measured restitution for these parcels.
        asset.set_friction(0.42, 0.32)
        mat = asset.stage.GetPrimAtPath("/sand/Materials/PhysMat")
        UsdPhysics.MaterialAPI(mat).GetRestitutionAttr().Clear()
    asset.add_col_sphere("sphere", ORIGIN, fill.radius)
    return export(asset)


def inventory(poses, contents):
    for target in (1, 2):
        pose = poses[f"tin_{contents.index(target)}"]
        fill = FILLS[target]
        xyz = Rotation.from_quat(pose[3:]).apply(fill.offsets) + pose[:3]
        for i, point in enumerate(xyz):
            yield f"{fill.name}_{i}", fill, tuple(map(float, point))


def particles(poses):
    return {
        key: rigid_cfg(key, particle(fill), xyz)
        for key, fill, xyz in inventory(poses, DEFAULT)
    }


def _inside(points):
    angles = (np.arange(SIDES) + 0.5) * math.tau / SIDES
    normals = np.stack((np.cos(angles), np.sin(angles)))
    limit = (RADIUS - WALL) * math.cos(math.pi / SIDES)
    # Use center containment to tolerate finite contact compression.
    return bool(np.all([
        np.all(points[:, :2] @ normals <= limit),
        np.all(points[:, 2] >= FLOOR),
        np.all(points[:, 2] <= HEIGHT - LID),
    ]))


def evidence(ctx, index, target):
    fill = FILLS[target]
    count = len(fill.offsets)
    if not count:
        return dict(retained=True, fill_mass_kg=0., local_positions_m=[])
    name = f"tin_{index}"
    positions = [
        obj_pos(ctx, f"{fill.name}_{i}") for i in range(count)
    ]
    rotation = Rotation.from_quat(obj_quat_xyzw(ctx, name))
    points = rotation.inv().apply(positions - obj_pos(ctx, name))
    return dict(
        retained=_inside(points),
        fill_mass_kg=LOAD,
        particle_radius_m=fill.radius,
        local_positions_m=points.tolist(),
    )

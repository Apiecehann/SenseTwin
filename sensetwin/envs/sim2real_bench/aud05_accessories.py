"""Build the neck cradle and soft-grip plectrum."""

from functools import lru_cache
import numpy as np
from .aud01_props import convex, export, surface, textured
from .mesh_kit import MeshAsset


@lru_cache(None)
def neck_rest():
    a = MeshAsset("BaiguoRest", kinematic=True)
    wood = textured(a, "mahogany", (0.54, 0.28, 0.15), 0.64)
    pad = a.mat("dark_eva", (0.039, 0.034, 0.033), roughness=0.93)
    # In the low orientation the two grained end faces face the camera.
    # The four inset foam strips stop short of the wooden shoulders.
    t = np.linspace(-1, 1, 33)
    half = 0.0425
    top = np.c_[half * t, 0.031 + 0.016 * t * t]
    bottom = np.c_[half * t, 0.004 + 0.005 * (1 - t * t)]
    right = np.c_[half - 0.009 * (1 - t * t), 0.0255 + 0.0215 * t]
    left = right * [-1, 1]
    arcs = [bottom, right, top[::-1], left[::-1]]
    outline = np.vstack([arc[:-1] for arc in arcs])
    a.add_extruded_polygon(
        "cradle_wood",
        outline,
        -0.020,
        0.020,
        wood,
        euler_deg=(90, 0, 0),
        bevel=0.0004,
    )
    backing(a, outline)
    pads(a, arcs, pad)
    return export(a)


def backing(a, outline):
    from scipy.spatial import Delaunay
    from shapely.geometry import Polygon

    polygon = Polygon(outline)
    for i, indices in enumerate(Delaunay(outline).simplices):
        triangle = outline[indices]
        if polygon.covers(Polygon(triangle)):
            convex(
                a,
                f"wood_{i}",
                [(x, y, z) for x, z in triangle for y in (-0.020, 0.020)],
            )


def pads(a, arcs, pad):
    for k, (arc, outward) in enumerate(
        zip(arcs, [(0, -1), (1, 0), (0, 1), (-1, 0)])
    ):
        # Inset side pads within the 85 mm envelope.
        curve = arc[4:-4] if k % 2 else arc
        outer = curve + np.array(outward) * 0.004
        strips(a, curve, outer, k, pad)


def strips(a, curve, outer, k, pad):
    for j in range(len(curve) - 1):
        section = [curve[j], curve[j + 1], outer[j + 1], outer[j]]
        pts = [(x, y, z) for y in (-0.018, 0.018) for x, z in section]
        faces = [
            (0, 1, 2, 3),
            (7, 6, 5, 4),
            (0, 4, 5, 1),
            (1, 5, 6, 2),
            (2, 6, 7, 3),
            (3, 7, 4, 0),
        ]
        surface(a, f"eva_{k}_{j}", pts, faces, pad, double_sided=True)
        convex(a, f"pad_{k}_{j}", pts)


@lru_cache(None)
def pick():
    a = MeshAsset("SoftGripPick", mass_kg=0.012)
    a.set_friction(1.15, 1, 0.02)
    grip = a.mat("pick_rubber", (0.095, 0.21, 0.26), roughness=0.82)
    nylon = a.mat("ivory_nylon", (0.89, 0.85, 0.70), roughness=0.43)
    a.add_beveled_box(
        "grip", (0, 0, 0.017), (0.018, 0.018, 0.034), grip, bevel=0.0015
    )
    a.add_col_box("col_grip", (0, 0, 0.017), (0.018, 0.018, 0.034))
    a.add_extruded_polygon(
        "blade",
        [(-0.006, 0.007), (0.006, 0.007), (0, 0.019)],
        0.002,
        0.004,
        nylon,
        bevel=0.0003,
    )
    convex(
        a,
        "col_blade",
        [
            (x, y, z)
            for x, y in [(-0.006, 0.007), (0.006, 0.007), (0, 0.019)]
            for z in (0.002, 0.004)
        ],
    )
    return export(a)

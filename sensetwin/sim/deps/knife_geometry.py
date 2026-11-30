"""Read the cutting edge from the reviewed knife mesh (docs/02-tasks §14)."""

from functools import lru_cache
from pxr import Usd, UsdGeom


@lru_cache(maxsize=8)
def knife_edge(path):
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Piece/Collision"))
    points = [tuple(p) for p in mesh.GetPointsAttr().Get()]
    samples = []
    for i in range(21):
        x = 0.01 * i
        ys = [p[1] for p in points if abs(p[0] - x) < 0.008]
        if ys:
            samples.append((x, min(ys), 0.0))
    if not samples:
        raise ValueError("knife collision mesh contains no blade edge samples")
    return tuple(samples)

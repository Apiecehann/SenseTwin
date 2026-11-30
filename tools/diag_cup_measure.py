"""What the reference cup measures as: the mesh, its rings, its volume and the constants they imply.

The ring grouping, the closed-shell volume and the comparison against ``tasks.move_cup.assets`` are the measurement
the tool's verdict rests on, so they live beside the two numbers they read (``Z_DECIMALS``, ``RADIUS_TOLERANCE``).
The face (``tools.diag_cup``) keeps ``main`` and the stages of a verify.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

Z_DECIMALS = 5
"""Decimals a height is rounded to when grouping mesh points into rings of revolution [-].

The reference cup is authored from a handful of exact rings (0, 0.0025, 0.0815, 0.0925 m), so this only has to absorb
float32 storage error. Uniform *slab* binning is not good enough and was tried first: it lands on empty slabs between
the sparse rings, and a max-radius profile built from empty slabs collapsed a 235 cm^3 envelope to 41 cm^3 and made a
hollow cup look 5% solid.
"""

RADIUS_TOLERANCE = 5.0e-4
"""Radius a measured value may differ from the task's constant by before the verdict fails [m]."""


@dataclass
class Ring:
    """One ring of revolution in a mesh.

    Attributes:
        z: Height of the ring above the mesh's own origin [m].
        outer: Largest radius on the ring [m]; the *inner* wall of a shell loses to it by construction.
        points: Number of mesh points on the ring [-].
    """

    z: float
    outer: float
    points: int


@dataclass
class Layer:
    """What one cup layer contains.

    Attributes:
        rings: Rings of revolution, sorted by height.
        material_volume: Volume enclosed by the mesh's triangles [m^3].
        schemas: ``(prim path, type name, applied schemas)`` for every prim.
        approximation: The mesh's ``physics:approximation``, or ``None`` if it declares no mesh collision.
        collision_enabled: The mesh's ``physics:collisionEnabled``, or ``None``.
        error: Why the layer could not be read, or ``None``.
    """

    rings: list[Ring] = field(default_factory=list)
    material_volume: float = 0.0
    schemas: list[tuple[str, str, tuple[str, ...]]] = field(default_factory=list)
    approximation: str | None = None
    collision_enabled: bool | None = None
    error: str | None = None

    @property
    def height(self) -> float:
        """Total height the rings span [m]."""
        return self.rings[-1].z - self.rings[0].z if self.rings else 0.0

    @property
    def base_radius(self) -> float:
        """Outer radius of the lowest ring [m]."""
        return self.rings[0].outer if self.rings else 0.0

    @property
    def rim_radius(self) -> float:
        """Outer radius of the highest ring [m]."""
        return self.rings[-1].outer if self.rings else 0.0

    @property
    def envelope_volume(self) -> float:
        """Volume of the solid of revolution through the rings' outer radii [m^3].

        Frustum between consecutive rings, which degenerates to a cylinder when the radii match. The step where a
        shell's lip begins is spanned by one frustum instead of a cylinder plus a step, which makes this an
        over-estimate by about 1.6% on the reference cup — stated rather than corrected, because the number is only
        ever used as the denominator of a hollowness ratio.
        """
        total = 0.0
        for low, high in zip(self.rings, self.rings[1:]):
            total += (
                math.pi
                / 3.0
                * (high.z - low.z)
                * (low.outer**2 + low.outer * high.outer + high.outer**2)
            )
        return total

    @property
    def solid_fraction(self) -> float:
        """Material volume over envelope volume [-]: ``1.0`` is solid, a shell's wall fraction is less."""
        envelope = self.envelope_volume
        return self.material_volume / envelope if envelope > 0.0 else float("nan")


def triangulate(counts, indices) -> np.ndarray:
    """Fan-triangulates the faces of a USD mesh.

    Args:
        counts: Per-face vertex counts.
        indices: Flattened face vertex indices.

    Returns:
        An ``(n, 3)`` int array of triangle indices.
    """
    triangles: list[tuple[int, int, int]] = []
    cursor = 0
    for count in counts:
        face = [int(indices[cursor + k]) for k in range(int(count))]
        cursor += int(count)
        for k in range(1, len(face) - 1):
            triangles.append((face[0], face[k], face[k + 1]))
    return np.asarray(triangles, dtype=np.int64)


def enclosed_volume(points: np.ndarray, triangles: np.ndarray) -> float:
    """Returns the volume enclosed by a triangle mesh, by the divergence theorem [m^3].

    Absolute, because the sign follows the winding and a mesh authored with inward normals is still a cup. The value is
    the **material** volume of a shell — the cavity is on the other side of the surface — which is exactly the quantity
    that decides the body's mass.

    Args:
        points: ``(n, 3)`` mesh vertices.
        triangles: ``(m, 3)`` triangle indices into ``points``.

    Returns:
        The enclosed volume [m^3].
    """
    a = points[triangles[:, 0]]
    b = points[triangles[:, 1]]
    c = points[triangles[:, 2]]
    return abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))


def rings(points: np.ndarray) -> list[Ring]:
    """Groups mesh points into rings of revolution and returns each ring's outer radius.

    Args:
        points: ``(n, 3)`` mesh vertices.

    Returns:
        Rings sorted by height.
    """
    rounded = np.round(points[:, 2], Z_DECIMALS)
    radius = np.linalg.norm(points[:, :2], axis=1)
    out = []
    for height in np.unique(rounded):
        on_ring = rounded == height
        out.append(Ring(float(height), float(radius[on_ring].max()), int(on_ring.sum())))
    return out


def read_layer(path: str) -> Layer:
    """Reads a USD layer's meshes, rings and physics schemas.

    Args:
        path: Absolute path to the USD layer.

    Returns:
        The layer's measurements.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(path)
    if stage is None:
        return Layer(error=f"pxr could not open {path}")

    out = Layer()
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    points: list[np.ndarray] = []
    triangle_parts: list[np.ndarray] = []
    offset = 0
    for prim in stage.Traverse():
        out.schemas.append((str(prim.GetPath()), str(prim.GetTypeName()), tuple(prim.GetAppliedSchemas())))
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        raw = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if raw is None or counts is None or indices is None:
            continue
        local = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in raw], dtype=np.float64)
        transform = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = local @ transform[:3, :3].T + transform[:3, 3]
        triangles = triangulate(counts, indices)
        points.append(world)
        triangle_parts.append(triangles + offset)
        offset += len(world)
        if UsdPhysics.MeshCollisionAPI(prim):
            value = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            out.approximation = None if value is None else str(value)
        if UsdPhysics.CollisionAPI(prim):
            value = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
            out.collision_enabled = None if value is None else bool(value)

    if not points:
        return Layer(error="no mesh with points in the layer")
    combined = np.concatenate(points, axis=0)
    out.rings = rings(combined)
    out.material_volume = enclosed_volume(combined, np.concatenate(triangle_parts, axis=0))
    return out


def report_layer(path: str, label: str, *, verbose: bool) -> tuple[Layer, bool]:
    """Prints one layer's measurements.

    Args:
        path: Path to the layer.
        label: Human label for the header.
        verbose: Print every prim and the full ring table.

    Returns:
        ``(layer, ok)`` — the measurement, and whether it is usable.
    """
    print(f"\n=== {label} ===\n{path}")
    layer = read_layer(path)
    if layer.error is not None:
        print(f"  UNREADABLE: {layer.error}")
        return layer, False

    print(f"  prims            {len(layer.schemas)}")
    if verbose:
        for prim_path, type_name, schemas in layer.schemas:
            print(f"  prim {prim_path} [{type_name or '-'}] {list(schemas)}")
    mesh_schemas = [s for s in layer.schemas if "Physics" in "".join(s[2])]
    if mesh_schemas:
        for prim_path, type_name, schemas in mesh_schemas:
            print(f"  physics schema   {prim_path} [{type_name or '-'}] {list(schemas)}")
        print(f"  approximation    {layer.approximation!r}  collisionEnabled={layer.collision_enabled!r}")
    else:
        print("  physics schema   NONE")
    rigid = [s for s in layer.schemas if "PhysicsRigidBodyAPI" in s[2]]
    print(f"  rigid body API   {'on ' + rigid[0][0] if rigid else 'ABSENT from the layer'}")

    print(f"  height           {layer.height:.5f} m")
    print(f"  rings            {len(layer.rings)} (largest radius found on each, which on a floor ring is the floor's")
    print("                   own edge rather than the outer wall at that height)")
    for ring in layer.rings:
        print(f"    z={ring.z:8.5f}  max r={ring.outer:8.5f} m  ({ring.points} points)")
    print(f"  material volume  {layer.material_volume * 1e6:.2f} cm^3")
    print(f"  envelope volume  {layer.envelope_volume * 1e6:.2f} cm^3")
    print(f"  solid fraction   {layer.solid_fraction:.3f}  (1.0 = solid, a shell's wall fraction is less)")
    return layer, True


def report_constants(layer: Layer) -> bool:
    """Compares ``tasks.move_cup.assets`` against the measurement.

    Args:
        layer: The measured reference cup.

    Returns:
        Whether every constant agrees within :data:`RADIUS_TOLERANCE`.
    """
    from tasks.move_cup.assets import (
        CUP_DENSITY,
        REFERENCE_CUP_BASE_RADIUS,
        REFERENCE_CUP_HEIGHT,
        REFERENCE_CUP_MATERIAL_VOLUME,
        REFERENCE_CUP_RIM_RADIUS,
    )

    print("\n=== constants vs measurement ===")
    checks = [
        ("height", REFERENCE_CUP_HEIGHT, layer.height, 5.0e-4),
        ("base radius", REFERENCE_CUP_BASE_RADIUS, layer.base_radius, RADIUS_TOLERANCE),
        ("rim radius", REFERENCE_CUP_RIM_RADIUS, layer.rim_radius, RADIUS_TOLERANCE),
        ("material volume", REFERENCE_CUP_MATERIAL_VOLUME, layer.material_volume, 1.0e-6),
    ]
    ok = True
    for name, declared, measured, tolerance in checks:
        delta = abs(declared - measured)
        flag = "ok  " if delta <= tolerance else "FAIL"
        ok = ok and delta <= tolerance
        print(f"  [{flag}] {name:<16} declared {declared:.6f}  measured {measured:.6f}  delta {delta:.2e}")
    mass = layer.material_volume * CUP_DENSITY
    print(f"  [info] mass at CUP_DENSITY {CUP_DENSITY:.0f} kg/m^3 = {mass:.5f} kg = {mass * 9.81:.3f} N")
    from tasks.move_cup.assets import CUP_HEIGHT, CUP_RADIUS

    proxy_mass = math.pi * CUP_RADIUS**2 * CUP_HEIGHT * CUP_DENSITY
    print(
        f"  [info] the proxy cylinder is {math.pi * CUP_RADIUS**2 * CUP_HEIGHT * 1e6:.1f} cm^3 = "
        f"{proxy_mass:.5f} kg = {proxy_mass * 9.81:.3f} N, {proxy_mass / mass:.2f}x the reference cup"
    )
    widening = layer.rim_radius - layer.base_radius
    print(
        f"  [info] the outer wall widens upward by {widening * 1000:.2f} mm over {layer.height * 1000:.1f} mm, "
        f"so the jaws' contact normal has an upward component"
    )
    return ok

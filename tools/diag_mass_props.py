"""Verifier: the dynamics the solver integrates, and the build warning that claims otherwise.

Every build of this scene prints, once per robot link::

    The rigid body at /World/envs/env_0/Robot/panda_link0 has a possibly invalid inertia tensor of
    {1.0, 1.0, 1.0} and a negative mass. Either specify correct values in the mass properties, or add
    collider(s) to any shape(s) that you wish to automatically compute mass properties for.

Eleven of those lines per build, in the middle of a 4096-environment log, is exactly the kind of noise that trains a
reader to skip warnings. It is also not obviously benign: the arm's dynamics are the mechanism behind every open
question about where a scripted grasp lands, so an arm carrying placeholder inertias would have explained a lot. This
tool decides it by measurement instead of by reading the message.

**The warning is a false positive, and the asset is doing what the USD specification says to do.** Read from the local
``pxr`` build rather than from documentation, :class:`UsdPhysics.MassAPI`'s own field docs say:

* ``physics:mass`` — "If non-zero, directly specifies the mass... **Note if mass is 0.0 it is ignored.**"
* ``physics:density`` — "If non-zero, specifies the density... density indirectly results in setting mass via
  (mass = density x volume of the object). How the volume is computed is up to implementation of the physics system.
  It is generally computed from the **collision approximation** rather than the graphical mesh."
* ``physics:diagonalInertia`` — "If non-zero... **Note if diagonalInertial is (0.0, 0.0, 0.0) it is ignored.**"

The Panda asset authors exactly that configuration on all eleven links — ``mass = 0`` (ignored), ``density = 1000``
(used), ``diagonalInertia = (0, 0, 0)`` (ignored), and **one collision mesh per link**. The warning asks for one of the
two things the asset already has, and reports an inertia of ``{1.0, 1.0, 1.0}`` that appears nowhere in it: that triple
is the reporter's own unset default, not the asset's value, which is the tell that it is describing a body it has not
resolved the mass properties of yet.

The check that settles it is arithmetic rather than documentary: with ``mass`` ignored and ``density`` authored, the
model's mass **must** be ``density x (collision mesh volume)``. This tool computes both independently — the volume from
the USD's own collision mesh, the mass from the model the solver actually integrates — and compares them, so it fails
if the sentinel is ever interpreted as a literal zero or as a negative mass. Measured: the identity holds to six
significant figures for all eleven links (``panda_link0``: 2.9964668e-3 m³ x 1000 = 2.99647 kg, model 2.99647 kg).

The per-link masses that fall out are the Panda's published ones, which is not a coincidence: the asset's collision
meshes are normalised so that their volume at density 1000 *is* the datasheet mass. That is why the same rule
reproduces the reference cup's 0.0437 kg (``tools/diag_cup.py``).

Exits non-zero if any robot body has a non-positive or non-finite mass, a degenerate inertia tensor, or a mass that
disagrees with the density-and-volume the asset specifies.

Usage::

    python tools/diag_mass_props.py                # the built model against the cached asset
    python tools/diag_mass_props.py --num-envs 2   # confirm the per-world bodies all agree
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# `python tools/diag_mass_props.py` puts `tools/` first on `sys.path`, where `tools/deps.py` shadows `deps`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

RELATIVE_TOLERANCE = 1.0e-4
"""Relative disagreement between the model's mass and the asset's density x volume that fails the check [-].

Six significant figures of agreement were measured, so this is loose by two orders of magnitude; it is set to catch a
sentinel read as a literal value (which would give 0 kg or -1 kg) rather than to police floating point.
"""

SUPPORTED_COLLIDERS = ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule")
"""Collider prim types whose volume this tool can compute [-].

Anything else is reported as unchecked rather than silently costing zero volume: a silent zero would look exactly like
the failure this tool exists to detect.
"""


def mesh_volume(points: np.ndarray, counts: np.ndarray, indices: np.ndarray) -> float:
    """Enclosed volume of a closed triangle mesh by the divergence theorem.

    ``V = 1/6 Σ (a · (b × c))`` over triangles: each triangle contributes the signed volume of the tetrahedron it forms
    with the origin, and for a closed surface the contributions outside the body cancel. The result is therefore
    independent of where the origin is, and the sign depends on winding — hence the absolute value at the call site.

    Args:
        points: ``(n, 3)`` vertex positions [m].
        counts: Per-face vertex counts.
        indices: Flattened face-vertex indices.

    Returns:
        The enclosed volume [m³].
    """
    if points.size == 0 or counts.size == 0:
        return 0.0
    volume = 0.0
    offset = 0
    for count in counts:
        if count == 3:
            a, b, c = points[indices[offset : offset + 3]]
            volume += float(np.dot(a, np.cross(b, c))) / 6.0
        offset += int(count)
    return abs(volume)


def _rows(matrix: object) -> np.ndarray:
    """Converts a ``Gf.Matrix4d`` to a 4x4 array without assuming an ``__array__`` protocol.

    USD's ``Gf`` matrices are row-vector convention — the translation is the **last row** — so a point transforms as
    ``p' = p @ M[:3, :3] + M[3, :3]``. Getting that backwards would rotate the mesh by the transpose of its real
    orientation, which for a symmetric volume like a link housing can still come out right by accident, so it is worth
    writing down.

    Args:
        matrix: A ``Gf.Matrix4d``.

    Returns:
        ``(4, 4)`` float64 array.
    """
    return np.array([[float(matrix[i][j]) for j in range(4)] for i in range(4)])  # type: ignore[index]


def collider_volume(prim: Usd.Prim, cache: UsdGeom.XformCache) -> tuple[float | None, list[str], int]:
    """Total volume of the collision shapes under a rigid body.

    Vertices are taken to world space first, so an authored scale is included rather than silently ignored. The Panda
    asset has no scale (unit transforms throughout), which is why the check below can be exact.

    Args:
        prim: The rigid body prim.
        cache: An ``XformCache``, reused because opening it per collider is the expensive part.

    Returns:
        ``(volume, kinds, count)`` — the total volume [m³], which prim types were found, and how many colliders there
        were. ``volume`` is ``None`` when any collider's type is not computable.
    """
    total = 0.0
    kinds: list[str] = []
    count = 0
    computable = True
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.HasAPI(UsdPhysics.CollisionAPI):
            continue
        count += 1
        kind = child.GetTypeName()
        kinds.append(str(kind))
        if kind == "Mesh":
            mesh = UsdGeom.Mesh(child)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            if points.size:
                matrix = _rows(cache.GetLocalToWorldTransform(child))
                points = points @ matrix[:3, :3] + matrix[3, :3]
            total += mesh_volume(
                points,
                np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64),
                np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64),
            )
        elif kind == "Cube":
            total += float(UsdGeom.Cube(child).GetSizeAttr().Get() or 2.0) ** 3
        elif kind == "Sphere":
            radius = float(UsdGeom.Sphere(child).GetRadiusAttr().Get() or 1.0)
            total += 4.0 / 3.0 * np.pi * radius**3
        elif kind in ("Cylinder", "Capsule"):
            if kind == "Cylinder":
                geom = UsdGeom.Cylinder(child)
                radius = float(geom.GetRadiusAttr().Get() or 1.0)
                height = float(geom.GetHeightAttr().Get() or 2.0)
            else:
                geom = UsdGeom.Capsule(child)
                radius = float(geom.GetRadiusAttr().Get() or 1.0)
                height = float(geom.GetHeightAttr().Get() or 2.0)
            total += np.pi * radius**2 * height + (4.0 / 3.0 * np.pi * radius**3 if kind == "Capsule" else 0.0)
        else:
            computable = False
    return (total if computable else None), kinds, count


def asset_mass_properties(path: str) -> dict[str, dict[str, object]]:
    """Reads the mass configuration the asset authors, per rigid body.

    Args:
        path: Path to the USD asset.

    Returns:
        Body name to ``{"mass", "density", "inertia", "volume", "colliders", "kinds"}``. ``mass`` is ``None`` when the
        attribute is unauthored.
    """
    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    out: dict[str, dict[str, object]] = {}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        api = UsdPhysics.MassAPI(prim)
        has_mass = prim.HasAPI(UsdPhysics.MassAPI)
        inertia = api.GetDiagonalInertiaAttr().Get() if has_mass else None
        volume, kinds, count = collider_volume(prim, cache)
        out[prim.GetName()] = {
            "mass": api.GetMassAttr().Get() if has_mass else None,
            "density": api.GetDensityAttr().Get() if has_mass else None,
            "inertia": None if inertia is None else (float(inertia[0]), float(inertia[1]), float(inertia[2])),
            "volume": volume,
            "colliders": count,
            "kinds": kinds,
        }
    return out


def built_bodies() -> dict[str, tuple[float, np.ndarray]]:
    """Reads mass and inertia off the model the solver integrates.

    The model, not a config: this is the only place the sentinel's interpretation is observable, and it is why the tool
    builds a scene instead of opening the asset and stopping there.

    Returns:
        Body name to ``(mass [kg], inertia diagonal [kg·m²])``, first occurrence per name so a multi-environment model
        does not report each body once per world.
    """
    from deps import NewtonManager

    model = NewtonManager.get_model()
    masses = np.asarray(model.body_mass.numpy(), dtype=np.float64).reshape(-1)
    inertia = np.asarray(model.body_inertia.numpy(), dtype=np.float64).reshape(len(masses), 3, 3)
    labels = list(model.body_label)
    out: dict[str, tuple[float, np.ndarray]] = {}
    for index, label in enumerate(labels):
        name = str(label).rsplit("/", 1)[-1]
        out.setdefault(name, (float(masses[index]), np.diag(inertia[index]).copy()))
    return out


def expected_mass(asset: dict[str, object]) -> tuple[float | None, str]:
    """Applies the spec's precedence rule to decide what the model's mass should be.

    ``mass`` wins when non-zero; otherwise ``density x volume`` applies; ``mass = 0`` is the spec's "ignored", not a
    zero-kilogram body — that distinction is the whole subject of this tool.

    Args:
        asset: One entry from :func:`asset_mass_properties`.

    Returns:
        ``(expected mass [kg] or None, human-readable rule)``. ``None`` means the asset does not determine a mass.
    """
    mass = asset["mass"]
    density = asset["density"]
    volume = asset["volume"]
    if mass is not None and float(mass) != 0.0:
        return float(mass), "physics:mass (authored non-zero)"
    if density is None or float(density) == 0.0:
        return None, "neither mass nor density is authored"
    if volume is None:
        return None, "density is authored but a collider type is not computable"
    return float(density) * float(volume), f"density {float(density):g} x volume {float(volume):.8g}"


def main() -> int:
    """Runs the verifier.

    Returns:
        ``0`` when the built robot's masses and inertias are the asset's, and are physically valid.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--asset", default=None, help="USD to compare against; defaults to the cached Panda")
    args = parser.parse_args()

    import assets.registry
    from tasks.move_cup.cfg import MoveCupPlayCfg
    from tasks.move_cup.env import MoveCupEnv

    path = args.asset or assets.registry.franka_usd_path()
    cfg = MoveCupPlayCfg()
    cfg.scene.num_envs = args.num_envs
    # The CUDA graph is deliberately *not* overridden.
    cfg.episode.length_s = 1000.0
    cfg.episode_length_s = 1000.0
    env = MoveCupEnv(cfg)

    asset = asset_mass_properties(path)
    built = built_bodies()
    print(f"asset  = {path}")
    print(f"model  = {args.num_envs} environment(s), {len(built)} distinct bodies\n")
    print(f"{'body':<20}{'model [kg]':>13}{'expected [kg]':>15}{'ratio':>12}{'inertia diag [kg m^2]':>34}  rule")
    failures: list[str] = []
    for name, (mass, inertia) in built.items():
        source = asset.get(name)
        if source is None:
            print(f"{name:<20}{mass:>13.6f}{'-':>15}{'-':>12}{str(np.round(inertia, 9)):>34}  (not from this asset)")
            continue
        want, rule = expected_mass(source)
        ratio = "-" if want is None else f"{mass / want:.8f}"
        shown = "-" if want is None else f"{want:.6f}"
        print(f"{name:<20}{mass:>13.6f}{shown:>15}{ratio:>12}"
              f"{str(np.round(inertia, 9)):>34}  {rule}")
        if not np.isfinite(mass) or mass <= 0.0:
            failures.append(f"{name}: mass {mass} is not a positive finite number")
        if not np.all(np.isfinite(inertia)) or np.any(inertia <= 0.0):
            failures.append(f"{name}: inertia diagonal {np.round(inertia, 12)} is not positive")
        if want is not None and abs(mass - want) > RELATIVE_TOLERANCE * max(abs(want), 1e-12):
            failures.append(f"{name}: model mass {mass:.8g} != {rule} = {want:.8g}")

    robot = [name for name in built if name.startswith("panda_")]
    total = sum(built[name][0] for name in robot)
    links = sum(built[name][0] for name in robot if name != "panda_link0")
    print(f"\n  robot bodies     {len(robot)} of {len(built)}; total {total:.4f} kg, "
          f"{links:.4f} kg excluding the fixed base link0")

    sentinel_mass = [name for name, source in asset.items() if source["mass"] in (None, 0.0)]
    sentinel_inertia = [name for name, source in asset.items() if source["inertia"] in (None, (0.0, 0.0, 0.0))]
    colliders = {name: source["colliders"] for name, source in asset.items()}
    print(f"  asset sentinels  {len(sentinel_mass)} of {len(asset)} bodies author mass 0 or unset, "
          f"{len(sentinel_inertia)} author inertia (0,0,0)")
    print(f"  colliders        {sorted(set(colliders.values()))} per body, types "
          f"{sorted({kind for source in asset.values() for kind in source['kinds']})}")
    if sentinel_mass and min(colliders.values()) >= 1:
        print(
            "\n  The build warning is a FALSE POSITIVE. mass 0 and inertia (0,0,0) are authored sentinels that the USD "
            "spec says to ignore, and a collision mesh is present on every body - which is the other thing the warning "
            "asks for. Its reported inertia {1.0, 1.0, 1.0} is its own unset default, not this asset's value."
        )
    else:
        print("\n  A body is missing the sentinel-plus-collider arrangement the warning depends on; re-check above.")

    if failures:
        print("", file=sys.stderr)
        for line in failures:
            print(f"FAIL: {line}", file=sys.stderr)
        return 1
    print(
        f"\nOK: every body the model integrates has a positive, finite mass whose value is the asset's own "
        f"density x collision volume to within {RELATIVE_TOLERANCE:g} relative, and a positive inertia. The arm's "
        f"dynamics are real; the warning can be ignored, and it must not be 'fixed' by authoring a mass onto the asset."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Task-facing lookups into the asset cache.

Callers ask for *named* assets — ``franka_usd_path()``, ``cup_usd_path("yellow")`` — and get an absolute local path,
or an exception that names the exact command which would make the asset available. Nothing here fetches implicitly:
a run must never stall on a silent download, and an offline machine must fail in one line rather than in the middle of
a scene build.

This module is pure stdlib, like the rest of :mod:`assets`.
"""

from __future__ import annotations

import os

from sensetwin.assets.cache import CacheStatus, cache_root, local_path, verify_asset
from sensetwin.assets.manifest import ASSETS, CUP_COLORS, CUPS, FRANKA, VASE, AssetSpec, get_spec

__all__ = [
    "AssetCacheError",
    "available",
    "cup_rigid_usd_path",
    "cup_usd_path",
    "franka_usd_path",
    "require",
    "require_complete",
    "vase_rigid_usd_path",
    "vase_usd_path",
]

from sensetwin.paths import ASSETS_DIR
WRAPPER_DIR: str = str(ASSETS_DIR / "wrappers")
"""Repo-authored USD layers that add what an upstream layer lacks.

These are **not** cache payloads: they are committed text layers that *reference* a cached file, so they stay small and
visible in review while the bytes they point at remain the upstream ones. A wrapper exists when the cached layer cannot
be used as-is — see :func:`cup_rigid_usd_path`.
"""


class AssetCacheError(RuntimeError):
    """Raised when a needed asset is absent from the local cache."""


def available(root: str | os.PathLike[str] | None = None) -> dict[str, CacheStatus]:
    """Reports the cache status of every declared asset set.

    Args:
        root: Cache root override.

    Returns:
        Asset name to status.
    """
    return {name: verify_asset(get_spec(name), root)[0] for name in sorted(ASSETS)}


def require_complete(
    spec: AssetSpec,
    root: str | os.PathLike[str] | None = None,
    *,
    what: str = "",
) -> AssetSpec:
    """Asserts that an asset set is fully cached.

    Args:
        spec: The asset set.
        root: Cache root override.
        what: Optional human description of the caller, used in the error message.

    Returns:
        The asset set, unchanged.

    Raises:
        AssetCacheError: If any file is missing or the wrong size.
    """
    status, statuses = verify_asset(spec, root)
    if status is CacheStatus.COMPLETE:
        return spec
    bad = [s for s in statuses if not s.ok]
    detail = ", ".join(f"{s.relative_path}{'' if s.present else ' (absent)'}" for s in bad[:4])
    if len(bad) > 4:
        detail += f", +{len(bad) - 4} more"
    missing_note = f" ({what} needs it)" if what else ""
    raise AssetCacheError(
        f"asset set {spec.name!r} is {status.value} in {cache_root(root) / spec.name}{missing_note}: {detail}\n"
        f"  fix: python -m assets fetch {spec.name}"
    )


def require(name: str, root: str | os.PathLike[str] | None = None, *, what: str = "") -> AssetSpec:
    """Asserts that a named asset set is fully cached.

    Args:
        name: Asset set name.
        root: Cache root override.
        what: Optional human description of the caller.

    Returns:
        The asset set.
    """
    return require_complete(get_spec(name), root, what=what)


def _path_of(spec: AssetSpec, relative_path: str, root: str | os.PathLike[str] | None) -> str:
    """Returns the cached absolute path of one declared file, after checking the set is complete.

    Args:
        spec: The asset set.
        relative_path: The file to resolve.
        root: Cache root override.

    Returns:
        Absolute path as a string.
    """
    require_complete(spec, root, what="the move-cup task")
    matches = [file for file in spec.files if file.relative_path == relative_path]
    if not matches:
        raise KeyError(f"{spec.name} declares no file {relative_path!r}")
    return str(local_path(spec, matches[0], root))


def franka_usd_path(root: str | os.PathLike[str] | None = None) -> str:
    """Returns the cached path of the Franka Panda root USD layer.

    The layer is the flat asset's root: spawning it composes the payload tree beside it, so this path is what a scene
    hands the simulator and the payloads are never named directly.

    Args:
        root: Cache root override.

    Returns:
        Absolute path to ``franka_panda.usda`` in the local cache.

    Raises:
        AssetCacheError: If the robot asset has not been fetched.
    """
    return _path_of(FRANKA, FRANKA.root_layers[0], root)


def cup_usd_path(color: str, root: str | os.PathLike[str] | None = None) -> str:
    """Returns the cached path of a cup USD.

    Args:
        color: One of :data:`assets.manifest.CUP_COLORS`.
        root: Cache root override.

    Returns:
        Absolute path to the cup's USD layer.

    Raises:
        KeyError: If the colour is unknown.
        AssetCacheError: If the cup asset has not been copied into the cache.
    """
    if color not in CUP_COLORS:
        raise KeyError(f"unknown cup {color!r}; known: {CUP_COLORS}")
    relative = next(layer for layer in CUPS.root_layers if layer.endswith(f"cup_{color}.usd"))
    return _path_of(CUPS, relative, root)


def cup_rigid_usd_path(color: str, root: str | os.PathLike[str] | None = None) -> str:
    """Returns the path of a cup wrapped in a rigid body.

    The cached reference cup cannot be spawned as a rigid body directly: its layer declares ``PhysicsCollisionAPI`` and
    ``PhysicsMeshCollisionAPI`` on the mesh and **no** ``PhysicsRigidBodyAPI`` anywhere, and isaaclab's USD-file spawner
    only *modifies* rigid-body properties — ``schemas.modify_rigid_body_properties`` returns ``False`` without applying
    the schema, where the shape spawners call the ``define_`` variant that applies it. Spawning the cached layer
    therefore fails at asset initialisation with ``Expected exactly one RigidBodyAPI prim ... found 0``.

    The committed wrapper layer in :data:`WRAPPER_DIR` supplies the missing schema and keeps the structure isaaclab
    expects (rigid body and mass APIs on the root, collision underneath). Nothing about the geometry, the collision
    approximation or the materials changes: they are still referenced from the cache, which is why this function
    verifies the cache is complete before handing out a path — a wrapper around a missing file is a confusing failure
    at scene build rather than a clear one here.

    Args:
        color: One of :data:`assets.manifest.CUP_COLORS`.
        root: Cache root override.

    Returns:
        Absolute path to the cup's rigid-body wrapper layer.

    Raises:
        KeyError: If the colour is unknown.
        AssetCacheError: If the cup asset set has not been copied into the cache.
    """
    if color not in CUP_COLORS:
        raise KeyError(f"unknown cup {color!r}; known: {CUP_COLORS}")
    require_complete(CUPS, root, what="the move-cup task")
    return os.path.join(WRAPPER_DIR, f"cup_{color}.usda")


def vase_usd_path(root: str | os.PathLike[str] | None = None) -> str:
    """Returns the cached path of the vase's USD layer.

    Args:
        root: Cache root override.

    Returns:
        Absolute path to the vase's mesh layer.

    Raises:
        AssetCacheError: If the vase asset set has not been copied into the cache.
    """
    return _path_of(VASE, VASE.root_layers[0], root)


def vase_rigid_usd_path(root: str | os.PathLike[str] | None = None) -> str:
    """Returns the path of the vase wrapped in a rigid body.

    The same wrapper rule as :func:`cup_rigid_usd_path`, for the same measured reason: the cached vase layer carries a
    material and ``MaterialBindingAPI`` on its mesh and **no** ``PhysicsRigidBodyAPI`` anywhere, and isaaclab's USD-file
    spawner only *modifies* rigid-body properties, so the raw layer cannot become a rigid body at all. The committed
    wrapper in :data:`WRAPPER_DIR` supplies the missing schema and references the cache for everything else, geometry and
    the albedo material included.

    Args:
        root: Cache root override.

    Returns:
        Absolute path to the vase's rigid-body wrapper layer.

    Raises:
        AssetCacheError: If the vase asset set has not been copied into the cache.
    """
    require_complete(VASE, root, what="the scene's painted object")
    return os.path.join(WRAPPER_DIR, "vase.usda")

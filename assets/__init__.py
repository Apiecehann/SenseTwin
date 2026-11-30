"""Module 03 — Assets: the local asset cache and the path resolver.

Design: ``docs/03-assets.md``. The framework never fetches an asset implicitly and never lets the simulator
reach for a ``https://`` URL: assets are declared as *sets* in :mod:`assets.manifest`, materialised into a local cache
by ``python -m assets fetch``, verified by size (and digest once frozen), and handed to the scene as absolute paths.

:mod:`assets.models` is the other kind of asset: a URDF or an MJCF **converted** into the cache by
``python -m assets convert``, keyed by the content of its source, and handed to the scene as a local USD path exactly
like a fetched one. Declared sets are downloaded, derived ones are produced — and one directory cannot follow both
rules, which is why they are separate.

Pure stdlib: importing this package starts no simulator, no ``pxr``, and no network request.
"""

from __future__ import annotations

from assets.cache import (
    REPO_ROOT,
    CacheStatus,
    FileStatus,
    cache_root,
    local_path,
    missing_files,
    sha256_of,
    verify_asset,
)
from assets.manifest import (
    ASSETS,
    CUP_COLORS,
    CUPS,
    FRANKA,
    NUCLEUS_ASSET_ROOT,
    NUCLEUS_ISAACLAB_DIR,
    AssetFile,
    AssetSpec,
    Provenance,
    get_spec,
    spec_names,
)
from assets.models import (
    MARKER,
    MODEL_DIR,
    cached_model_usd,
    converted_models,
    converted_usd_path,
    model_cache_entry,
    model_cache_key,
    models_root,
)
from assets.registry import AssetCacheError, available, cup_usd_path, franka_usd_path, require, require_complete

__all__ = [
    "ASSETS",
    "CUP_COLORS",
    "CUPS",
    "FRANKA",
    "MARKER",
    "MODEL_DIR",
    "NUCLEUS_ASSET_ROOT",
    "NUCLEUS_ISAACLAB_DIR",
    "REPO_ROOT",
    "AssetCacheError",
    "AssetFetchError",
    "AssetFile",
    "AssetSpec",
    "CacheStatus",
    "FileStatus",
    "Provenance",
    "available",
    "cache_root",
    "cached_model_usd",
    "converted_models",
    "converted_usd_path",
    "cup_usd_path",
    "franka_usd_path",
    "get_spec",
    "local_path",
    "missing_files",
    "model_cache_entry",
    "model_cache_key",
    "models_root",
    "require",
    "require_complete",
    "sha256_of",
    "spec_names",
    "verify_asset",
]


def __getattr__(name: str):
    """Exposes :class:`assets.fetch.AssetFetchError` without importing the network stack eagerly (PEP 562).

    Args:
        name: Attribute being looked up.

    Returns:
        The requested attribute.

    Raises:
        AttributeError: If the attribute is unknown.
    """
    if name == "AssetFetchError":
        from assets.fetch import AssetFetchError

        globals()[name] = AssetFetchError
        return AssetFetchError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

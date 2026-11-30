"""The local asset cache: where asset files live, and whether they are complete.

The cache is a plain directory tree whose layout mirrors each asset's ``origin``, so a relative path in a manifest is
also the path inside the cache. Its root is, in order:

1. ``$OSL_ASSETS``, if set — the escape hatch for a shared or pre-populated cache;
2. ``<repository root>/assets`` — the default, where :mod:`assets.fetch` writes.

Nothing here touches the network or the simulator: this module answers "is the cache complete?" and
:mod:`assets.fetch` is what fills it.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from assets.manifest import AssetFile, AssetSpec

__all__ = [
    "CacheStatus",
    "FileStatus",
    "REPO_ROOT",
    "cache_root",
    "file_status",
    "local_path",
    "local_path_of",
    "missing_files",
    "verify_asset",
]

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
"""Repository root, inferred from this file's location."""

_HASH_CHUNK = 1 << 20


class CacheStatus(StrEnum):
    """Completeness of one asset set in the cache."""

    MISSING = "missing"
    """No file of the set is present."""

    PARTIAL = "partial"
    """Some files are present, or some have the wrong size/digest."""

    COMPLETE = "complete"
    """Every declared file is present and verified."""


@dataclass(frozen=True, slots=True)
class FileStatus:
    """Verification result for one file.

    Attributes:
        relative_path: The file, relative to the cache root.
        present: Whether the file exists.
        size: Size on disk in bytes, or ``-1`` when absent.
        size_ok: Whether the size matches the manifest (always ``True`` when the manifest declares ``0``).
        digest_ok: Whether the digest matches, or ``None`` when the manifest has no digest (not checked).
    """

    relative_path: str
    present: bool
    size: int
    size_ok: bool
    digest_ok: bool | None

    @property
    def ok(self) -> bool:
        """Whether this file satisfies the manifest."""
        return self.present and self.size_ok and self.digest_ok is not False


def cache_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Resolves the cache root.

    Args:
        root: Explicit override; wins over everything else.

    Returns:
        The cache root. The directory is not created here.
    """
    if root is not None:
        return Path(root)
    env_root = os.environ.get("OSL_ASSETS")
    if env_root:
        return Path(env_root)
    return REPO_ROOT / "assets"


def sha256_of(path: str | os.PathLike[str]) -> str:
    """Computes the SHA-256 digest of a file.

    Args:
        path: File to hash.

    Returns:
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def local_path(spec: AssetSpec, file: AssetFile, root: str | os.PathLike[str] | None = None) -> Path:
    """Returns where one file of an asset set lives in the cache.

    Args:
        spec: The asset set.
        file: A member of the set.
        root: Cache root override.

    Returns:
        The absolute path inside the cache.
    """
    return cache_root(root) / spec.name / file.relative_path


def local_path_of(
    spec: AssetSpec,
    relative_path: str,
    root: str | os.PathLike[str] | None = None,
) -> Path:
    """Returns where one declared file of an asset set lives in the cache.

    Args:
        spec: The asset set.
        relative_path: A path declared in the set.
        root: Cache root override.

    Returns:
        The absolute path inside the cache.

    Raises:
        KeyError: If the set does not declare that path.
    """
    for file in spec.files:
        if file.relative_path == relative_path:
            return local_path(spec, file, root)
    raise KeyError(f"{spec.name} declares no file {relative_path!r}")


def file_status(
    spec: AssetSpec,
    file: AssetFile,
    root: str | os.PathLike[str] | None = None,
    *,
    check_digest: bool = False,
) -> FileStatus:
    """Verifies one file against its manifest entry.

    Args:
        spec: The asset set.
        file: The file to check.
        root: Cache root override.
        check_digest: Whether to hash the file. Hashing ~11 MB is fast, but it is off by default so the cheap
            existence/size check can run on every environment construction.

    Returns:
        The verification result.
    """
    path = local_path(spec, file, root)
    if not path.is_file():
        return FileStatus(file.relative_path, present=False, size=-1, size_ok=False, digest_ok=None)
    size = path.stat().st_size
    size_ok = file.size == 0 or size == file.size
    digest_ok: bool | None = None
    if check_digest and file.sha256 is not None:
        digest_ok = sha256_of(path) == file.sha256
    return FileStatus(file.relative_path, present=True, size=size, size_ok=size_ok, digest_ok=digest_ok)


def verify_asset(
    spec: AssetSpec,
    root: str | os.PathLike[str] | None = None,
    *,
    check_digest: bool = False,
) -> tuple[CacheStatus, tuple[FileStatus, ...]]:
    """Verifies a whole asset set.

    Args:
        spec: The asset set to verify.
        root: Cache root override.
        check_digest: Whether to hash every file.

    Returns:
        The set's status and the per-file results, in manifest order.
    """
    statuses = tuple(file_status(spec, file, root, check_digest=check_digest) for file in spec.files)
    if not any(status.present for status in statuses):
        return CacheStatus.MISSING, statuses
    if all(status.ok for status in statuses):
        return CacheStatus.COMPLETE, statuses
    return CacheStatus.PARTIAL, statuses


def missing_files(
    spec: AssetSpec,
    root: str | os.PathLike[str] | None = None,
    *,
    check_digest: bool = False,
) -> tuple[FileStatus, ...]:
    """Returns the files of a set that are absent, truncated or corrupt.

    Args:
        spec: The asset set.
        root: Cache root override.
        check_digest: Whether to hash every file.

    Returns:
        The failing file results, empty when the set is complete.
    """
    _, statuses = verify_asset(spec, root, check_digest=check_digest)
    return tuple(status for status in statuses if not status.ok)

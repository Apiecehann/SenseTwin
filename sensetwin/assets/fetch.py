"""Populating the local asset cache: download from declared URLs, copy from a local directory, verify, and freeze digests.

Fetching is *not* import-time behaviour. A run either finds a complete cache and starts, or fails with the exact
command that would fill it (see :mod:`assets.registry`). Nothing in the framework downloads on its own.

Every file is written to a sibling ``.part`` file and moved into place with :func:`os.replace`, so an interrupted
fetch can never leave a half-written USD that later passes a naive existence check. Verification is by size always,
and by SHA-256 whenever the manifest has been frozen (``python -m assets freeze``).
"""

from __future__ import annotations

import http.client
import os
import shutil
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable

from sensetwin.assets.cache import CacheStatus, FileStatus, cache_root, file_status, local_path, sha256_of, verify_asset
from sensetwin.assets.manifest import AssetFile, AssetSpec, Provenance, get_spec, spec_names

__all__ = [
    "AssetFetchError",
    "fetch_all",
    "fetch_asset",
    "fetch_file",
    "freeze_asset",
    "freeze_source_lines",
]

_USER_AGENT = "osl-asset-fetcher/0.1 (+local cache; declared public assets)"
_TIMEOUT_S = 60.0


class AssetFetchError(RuntimeError):
    """Raised when a file cannot be downloaded or copied."""


def _report(downloaded: int, total: int, label: str) -> None:
    """Prints a one-line progress report.

    Args:
        downloaded: Bytes written so far.
        total: Expected total bytes, or ``0`` when unknown.
        label: What is being fetched.
    """
    if total:
        print(f"  {label}: {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
    else:
        print(f"  {label}: {downloaded / 1e6:.1f} MB", flush=True)


def _download(url: str, destination: str, expected_size: int, *, attempts: int = 4) -> None:
    """Streams a URL to a file, resuming partial downloads and retrying transient failures.

    The public asset bucket occasionally ends a connection early; a truncated USD would otherwise pass an existence
    check and fail much later as an unreadable prim. Each attempt resumes from the byte count already on disk with a
    ``Range`` header, and falls back to a fresh download if the server ignores the range.

    Args:
        url: Source URL.
        destination: File to write; a pre-existing file is treated as a partial download.
        expected_size: Size from the manifest, or ``0`` when unknown.
        attempts: How many times to try before giving up.

    Raises:
        AssetFetchError: If the request keeps failing or the size never matches.
    """
    last_error: str = "no attempt made"
    for _ in range(attempts):
        written = os.path.getsize(destination) if os.path.exists(destination) else 0
        headers = {"User-Agent": _USER_AGENT}
        mode = "wb"
        if written and (not expected_size or written < expected_size):
            headers["Range"] = f"bytes={written}-"
            mode = "ab"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
                if mode == "ab" and getattr(response, "status", 200) != 206:
                    written, mode = 0, "wb"  # server ignored the range: start over
                with open(destination, mode) as handle:
                    while chunk := response.read(1 << 20):
                        handle.write(chunk)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,  # IncompleteRead / RemoteDisconnected: a truncated response
            TimeoutError,
            OSError,
        ) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        written = os.path.getsize(destination)
        if expected_size == 0 or written == expected_size:
            return
        last_error = f"got {written} bytes, manifest declares {expected_size}"
        if written > expected_size:
            # A changed upstream file cannot be fixed by requesting bytes beyond its end.
            break
    raise AssetFetchError(f"could not download {url} in {attempts} attempts: {last_error}")


def fetch_file(
    spec: AssetSpec,
    file: AssetFile,
    root: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> FileStatus:
    """Makes one file present and correct in the cache.

    Args:
        spec: The asset set.
        file: The file to fetch.
        root: Cache root override.
        force: Re-fetch even if the file is already verified.
        verbose: Print progress.

    Returns:
        The verification result after fetching.

    Raises:
        AssetFetchError: If the source is unreachable or the bytes are wrong.
    """
    if not force:
        existing = file_status(spec, file, root, check_digest=file.sha256 is not None)
        if existing.ok:
            return existing

    destination = local_path(spec, file, root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")

    if spec.provenance in (Provenance.NUCLEUS, Provenance.HTTPS):
        # An interruption between download and rename can leave a complete file.
        recovered = (
            not force and file.sha256 is not None and part.is_file()
            and part.stat().st_size == file.size and sha256_of(part) == file.sha256
        )
        if not recovered:
            _download(spec.url_for(file), str(part), file.size)
    else:
        source = spec.source_for(file)
        if not os.path.isfile(source):
            raise AssetFetchError(
                f"{source} does not exist; {spec.name} has local provenance and needs the source directory present"
            )
        shutil.copyfile(source, part)
        actual = os.path.getsize(part)
        if file.size and actual != file.size:
            part.unlink(missing_ok=True)
            raise AssetFetchError(f"{source}: got {actual} bytes, manifest declares {file.size}")
    if file.sha256 is not None and sha256_of(part) != file.sha256:
        part.unlink(missing_ok=True)
        raise AssetFetchError(f"{spec.name}/{file.relative_path} failed SHA-256 verification before installation")
    os.replace(part, destination)

    status = file_status(spec, file, root, check_digest=file.sha256 is not None)
    if not status.ok:
        raise AssetFetchError(
            f"{spec.name}/{file.relative_path} failed verification after fetching "
            f"(size={status.size}, expected={file.size}, digest_ok={status.digest_ok})"
        )
    return status


def fetch_asset(
    spec: AssetSpec,
    root: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> CacheStatus:
    """Fetches every file of one asset set.

    Args:
        spec: The asset set.
        root: Cache root override.
        force: Re-fetch every file.
        verbose: Print progress.

    Returns:
        The set's status afterwards.
    """
    if verbose:
        print(f"[{spec.name}] {len(spec.files)} files, {spec.total_bytes / 1e6:.1f} MB -> {cache_root(root) / spec.name}")
    for file in spec.files:
        fetch_file(spec, file, root, force=force, verbose=verbose)
    status, _ = verify_asset(spec, root, check_digest=True)
    return status


def fetch_all(
    names: Iterable[str] | None = None,
    root: str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, CacheStatus]:
    """Fetches several asset sets.

    Args:
        names: Asset names; defaults to every declared set.
        root: Cache root override.
        force: Re-fetch every file.
        verbose: Print progress.

    Returns:
        Name to status, for every requested set.
    """
    requested = tuple(names) if names else spec_names()
    return {name: fetch_asset(get_spec(name), root, force=force, verbose=verbose) for name in requested}


def freeze_asset(
    spec: AssetSpec,
    root: str | os.PathLike[str] | None = None,
) -> dict[str, tuple[int, str | None]]:
    """Reads the actual size and digest of every file of a set from the cache.

    Args:
        spec: The asset set (must be complete).
        root: Cache root override.

    Returns:
        Relative path to ``(size, sha256)``.

    Raises:
        AssetFetchError: If a file is missing, so a manifest cannot be frozen from an incomplete cache.
    """
    frozen: dict[str, tuple[int, str | None]] = {}
    for file in spec.files:
        path = local_path(spec, file, root)
        if not path.is_file():
            raise AssetFetchError(f"cannot freeze {spec.name}: {file.relative_path} is missing from the cache")
        frozen[file.relative_path] = (path.stat().st_size, sha256_of(path))
    return frozen


def freeze_source_lines(spec: AssetSpec, root: str | os.PathLike[str] | None = None) -> list[str]:
    """Renders a frozen manifest as Python ``AssetFile`` lines, ready to paste into :mod:`assets.manifest`.

    Args:
        spec: The asset set.
        root: Cache root override.

    Returns:
        One source line per file.
    """
    frozen = freeze_asset(spec, root)
    return [
        f'        AssetFile("{file.relative_path}", {frozen[file.relative_path][0]}, '
        f'"{frozen[file.relative_path][1]}"'
        + (f", source_url={file.source_url!r}" if file.source_url else "")
        + "),"
        for file in spec.files
    ]

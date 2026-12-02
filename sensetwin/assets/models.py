"""Model files in the cache: a URDF or an MJCF, converted once and then resolved like any other asset.

Every other asset in this package is **declared**: a manifest entry names its files, their sizes and their digests, and
``python -m assets fetch`` materialises them. A model file is the other kind — a **derived** asset. The source is a
file the caller owns, the USD beside it is produced from that source by :func:`deps.models.convert_model`, and there is
nothing to declare because there is nothing to download.

So the derived cache has its own rules, and they are these:

* **The key is the source's content**, not its path or its timestamp: ``<stem>-<12 hex of sha256>``. Rewriting a model
  file with the same bytes re-uses the conversion; editing a comment in it re-converts, which is the reading a
  timestamp cannot give and the one an experiment needs to be reproducible.
* **An entry is self-describing.** ``source.json`` inside it names the source it came from, its format, its size, its
  full digest and the root layer's path within the entry. A cache that a later reader has to reverse-engineer is a
  cache that gets deleted.
* **Conversion is atomic enough to be interrupted.** The converter writes into ``<entry>.part`` and the finished
  directory is moved into place with :func:`os.replace`, so a half-written payload can never be resolved as a model —
  the same rule :mod:`assets.fetch` follows for a truncated file, for the same reason.
* **Only the source is hashed.** A mesh or texture the URDF/MJCF references is read by the converter, so editing one of
  those in place does not re-convert anything. ``force=True`` (CLI: ``--force``) is the honest answer to that, and it
  is deliberately not automatic: re-converting on every call would make a run's asset state depend on a file's
  modification time.

This module keeps :mod:`assets` stdlib-only at import: :mod:`deps.models` is imported for the conversion, and it
imports neither ``pxr`` nor the converters until a model is actually converted.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from sensetwin.assets.cache import cache_root, sha256_of
from sensetwin.sim.install.models import (
    ModelConversionError,
    convert_model,
    model_format,
)

__all__ = [
    "MARKER",
    "MODEL_DIR",
    "cached_model_usd",
    "converted_usd_path",
    "model_cache_entry",
    "model_cache_key",
    "models_root",
]

MODEL_DIR: str = "models"
"""Directory under the cache root that holds converted model files.

Sibling to the declared sets (``<root>/franka_panda``, ``<root>/cups``) and separate from them on purpose: those are
verified against a manifest, this one is keyed by content, and one directory cannot follow two rules.
"""

MARKER: str = "source.json"
"""Name of the file inside an entry that records what produced it."""


def models_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Returns the directory converted model files live in.

    Args:
        root: Cache root override, resolved exactly as the declared sets resolve it.

    Returns:
        ``<cache root>/models``. Not created here.
    """
    return cache_root(root) / MODEL_DIR


def model_cache_key(source: str | os.PathLike[str]) -> str:
    """Returns the cache key of a model file: its stem plus the first 12 hex digits of its digest.

    Args:
        source: Path to a model file.

    Returns:
        The key, e.g. ``"two_link-1a2b3c4d5e6f"``.

    Raises:
        ModelFormatError: If the suffix names no format this framework converts.
        ModelConversionError: If the file is absent.
    """
    path = Path(source)
    model_format(path)
    if not path.is_file():
        raise ModelConversionError(f"no model file at {path}; nothing to convert")
    return f"{path.stem}-{sha256_of(path)[:12]}"


def model_cache_entry(source: str | os.PathLike[str], root: str | os.PathLike[str] | None = None) -> Path:
    """Returns where a model file's conversion lives in the cache.

    Args:
        source: Path to a model file.
        root: Cache root override.

    Returns:
        The entry directory, whether or not it has been converted yet.

    Raises:
        ModelFormatError: If the suffix names no format this framework converts.
        ModelConversionError: If the file is absent.
    """
    return models_root(root) / model_cache_key(source)


def cached_model_usd(entry: str | os.PathLike[str]) -> str | None:
    """Returns the root layer of a converted entry, or ``None`` when it has not been converted.

    Args:
        entry: An entry directory, from :func:`model_cache_entry`.

    Returns:
        Absolute path of the converted root layer, or ``None`` when the entry or its marker is absent — or when the
        root layer the marker names is not there, which is a cache that was emptied rather than one that never was.
    """
    directory = Path(entry)
    marker = directory / MARKER
    if not marker.is_file():
        return None
    try:
        recorded: dict[str, Any] = json.loads(marker.read_text(encoding="utf-8"))
        usd = directory / str(recorded["usd"]).replace("/", os.sep)
    except (KeyError, ValueError):
        return None
    return str(usd) if usd.is_file() else None


def converted_usd_path(
    source: str | os.PathLike[str],
    *,
    root: str | os.PathLike[str] | None = None,
    force: bool = False,
) -> str:
    """Converts a model file if it is not already in the cache, and returns the USD to spawn.

    Args:
        source: Path to a ``.urdf``, ``.xml`` or ``.mjcf`` file.
        root: Cache root override.
        force: Convert again even when the entry is already there.

    Returns:
        Absolute path of the converted root layer.

    Raises:
        ModelFormatError: If the suffix names no format this framework converts.
        ModelConversionError: If the source is absent, the converter is missing, or the conversion fails.
    """
    path = Path(source)
    entry = model_cache_entry(path, root)
    cached = cached_model_usd(entry)
    if cached is not None and not force:
        return cached
    return _convert_into_entry(path, entry)


def _convert_into_entry(source: Path, entry: Path) -> str:
    """Converts *source* into *entry*, through a ``.part`` directory and a marker file.

    Args:
        source: Path to the model file.
        entry: The cache entry directory to produce.

    Returns:
        Absolute path of the converted root layer.

    Raises:
        ModelConversionError: If the conversion fails.
    """
    part = entry.with_name(entry.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    try:
        usd = convert_model(source, part, comment=f"Converted from {source.name} by OSL.")
        relative = os.path.relpath(usd, part).replace(os.sep, "/")
        payload = {
            "source": str(source.resolve()),
            "format": model_format(source),
            "bytes": source.stat().st_size,
            "sha256": sha256_of(source),
            "usd": relative,
        }
        (part / MARKER).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        entry.parent.mkdir(parents=True, exist_ok=True)
        if entry.exists():
            shutil.rmtree(entry)
        os.replace(part, entry)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return str(entry / Path(relative))


def converted_models(root: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Lists every converted model in the cache, keyed by the source it came from.

    Args:
        root: Cache root override.

    Returns:
        Source path to converted root layer, for the entries whose marker names a source.
    """
    entries: dict[str, str] = {}
    directory = models_root(root)
    if not directory.is_dir():
        return entries
    for entry in sorted(path for path in directory.iterdir() if path.is_dir()):
        usd = cached_model_usd(entry)
        if usd is None:
            continue
        try:
            source = str(json.loads((entry / MARKER).read_text(encoding="utf-8"))["source"])
        except (KeyError, ValueError):
            continue
        entries[source] = usd
    return entries

"""Reading the Zarr copy: the ``zarr`` package's reader over the store this framework writes.

The store's layout belongs to the package that defines the format, so this module asks for the three things it needs by
name - the manifest on the root group, the episode groups, and each episode's three arrays - and lets the library parse
whatever is underneath. That is what makes a store written by a *different* version of Zarr readable: the same call
opens the v3 stores the writer produces now and the v2 stores it produced before, and reports which one it found rather
than branching on it.

What this module does own is the error type. A path that is not a store, a store with no manifest, a store with no
episode group, an episode missing ``action``, and an array whose metadata cannot be parsed each leave as
:class:`~export.episode.ExportError` naming the file, rather than as a ``KeyError`` or a JSON traceback from three
layers into the exporter.

::

    <root>/
      zarr.json                    attributes: the manifest
      episode_0000/                attributes: the episode's single-valued facts
        observation.state/         the arrays, read through the library
        action/
        timestamp/
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.learning.export.dataset import Dataset
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.readers import assemble
from sensetwin.learning.export.sensors import read_zarr_sensors
from sensetwin.learning.export.writers.hdf5 import IMAGE_PREFIX

__all__ = ["ZarrReader"]

STATE = "observation.state"
ACTION = "action"
TIMESTAMP = "timestamp"

_MARKERS = ("zarr.json", ".zgroup")
"""What a store looks like on disk: v3 writes a ``zarr.json`` per node, v2 wrote a ``.zgroup`` at each group's root."""


class ZarrReader:
    """Reads a dataset written as a Zarr hierarchy."""

    format = "zarr"

    def root(self, path: str | Path) -> Path:
        """Returns the store directory a path names.

        Args:
            path: The directory.

        Returns:
            The directory.

        Raises:
            ExportError: If it holds neither a v3 nor a v2 store.
        """
        target = Path(path)
        if not any((target / marker).exists() for marker in _MARKERS):
            raise ExportError("zarr", f"{target} has no {' or '.join(_MARKERS)}, so it is not a Zarr store")
        return target

    def manifest(self, path: str | Path) -> dict[str, Any]:
        """Reads the manifest out of the root group's attributes.

        Args:
            path: The store directory.

        Returns:
            The stored manifest.

        Raises:
            ExportError: If the attribute is not there.
        """
        root = self.root(path)
        attributes = _group(root).attrs
        if "manifest" not in attributes:
            raise ExportError("zarr", f"{root} carries no 'manifest' attribute")
        return attributes["manifest"]

    def read(self, path: str | Path) -> Dataset:
        """Reads every episode.

        Args:
            path: The store directory.

        Returns:
            The dataset.

        Raises:
            ExportError: If the manifest is absent, there is no episode group, an episode is missing an array, or an
                array cannot be read.
        """
        root = self.root(path)
        group = _group(root)
        manifest = self.manifest(root)
        names = sorted(name for name, _ in group.groups() if name.startswith("episode_"))
        if not names:
            raise ExportError("zarr", f"{root} holds no episode_ group")
        episodes = []
        for name in names:
            episode = group[name]
            missing = [
                array for array in (STATE, ACTION, TIMESTAMP) if not _holds(episode, array, root / name / array)
            ]
            if missing:
                raise ExportError("zarr", f"{root / name} is missing the array(s) {missing}")
            try:
                index = int(name.rsplit("_", 1)[1])
            except ValueError:
                raise ExportError(
                    "zarr", f"{root / name} is not named episode_<index>, so its order in the dataset is unknown"
                ) from None
            image_views = [
                name for name in _arrays(episode, root / name) if name.startswith(IMAGE_PREFIX)
            ]
            episodes.append(
                {
                    "index": index,
                    "sensed": read_zarr_sensors(episode),
                    "state": _array(episode, STATE, root / name / STATE),
                    "action": _array(episode, ACTION, root / name / ACTION),
                    "timestamp": _array(episode, TIMESTAMP, root / name / TIMESTAMP),
                    "meta": dict(episode.attrs).get("meta"),
                    "video": {
                        array[len(IMAGE_PREFIX) :]: _array(episode, array, root / name / array)
                        for array in sorted(image_views)
                    },
                }
            )
        return assemble(manifest, episodes, path=root)


def _group(path: Path) -> Any:
    """Opens a store's root group for reading, naming what is wrong when it cannot.

    Args:
        path: The store directory.

    Returns:
        The root group.

    Raises:
        ExportError: If ``zarr`` is missing, or the directory is not a group it can read.
    """
    zarr = _zarr()
    try:
        return zarr.open_group(str(path), mode="r")
    except (OSError, ValueError, zarr.errors.BaseZarrError) as exc:
        raise ExportError("zarr", f"{path} is not a Zarr store this package can read: {exc}") from exc


def _holds(group: Any, name: str, path: Path) -> bool:
    """Returns whether a group holds an array by that name, naming the file when that cannot be decided.

    Asked one name at a time rather than by listing the group's children, and the difference is the error message: the
    library *builds* a node in order to list it, so enumerating a group that holds one array with unreadable metadata
    fails without saying which array it was. Asking for a known name keeps the failure at the file.

    Args:
        group: The episode's group.
        name: Array name, e.g. ``"observation.state"``.
        path: Its directory, for the error message.

    Returns:
        Whether the array is there.

    Raises:
        ExportError: If the array's presence cannot be decided, which is what unreadable metadata looks like here.
    """
    zarr = _zarr()
    try:
        return name in group
    except (OSError, ValueError, zarr.errors.BaseZarrError) as exc:
        raise ExportError("zarr", f"{path} cannot be read: {exc}") from exc


def _arrays(group: Any, path: Path) -> list[str]:
    """Returns the names of the arrays a group holds, naming the directory when that cannot be read.

    The one place enumeration is used rather than a look-up by a known name, because the array names *are* the answer
    here: which camera views an episode carries is what the writer put there. Guarded like every other read, for the
    same reason - a node the library cannot build is a directory a reader has to name.

    Args:
        group: The episode's group.
        path: Its directory, for the error message.

    Returns:
        The array names, in the store's own order.

    Raises:
        ExportError: If the group's children cannot be listed.
    """
    zarr = _zarr()
    try:
        return [str(name) for name, _ in group.arrays()]
    except (OSError, ValueError, zarr.errors.BaseZarrError) as exc:
        raise ExportError("zarr", f"{path} cannot be listed: {exc}") from exc


def _array(group: Any, name: str, path: Path) -> np.ndarray:
    """Reads one stored array by name, naming the file when it cannot be read.

    The lookup is inside the same guard as the read, because in a store they are the same act: the library builds the
    array from the metadata node beside the chunks, so corrupt metadata fails *at the name* rather than at the bytes.
    That is the failure a directory format has and a single file does not - either node can be missing or unreadable
    while the rest of the store reads perfectly - and a training script's next move is to look at that file.

    Args:
        group: The episode's group.
        name: Array name, e.g. ``"observation.state"``.
        path: Its directory, for the error message.

    Returns:
        The array.

    Raises:
        ExportError: If the array's metadata or a chunk cannot be read.
    """
    zarr = _zarr()
    try:
        return np.asarray(group[name][:])
    except (OSError, ValueError, zarr.errors.BaseZarrError) as exc:
        raise ExportError("zarr", f"{path} cannot be read: {exc}") from exc


def _zarr():
    """Imports ``zarr``, naming the package when it is missing.

    Raises:
        ExportError: If ``zarr`` is not importable.
    """
    try:
        import zarr
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("format", f"reading zarr needs the zarr package, which is not importable: {exc}") from exc
    return zarr

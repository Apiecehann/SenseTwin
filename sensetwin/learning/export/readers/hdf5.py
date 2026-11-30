"""Reading the HDF5 copy: one group per episode, one dataset per channel, metadata as JSON attributes.

The layout is :mod:`export.writers.hdf5`'s, read the way any other consumer would read it - ``h5py``, the group names
off the file, and the manifest out of the root attribute rather than off the caller's sleeve:

::

    <root>.h5
      attrs: manifest          Dataset.to_dict(), as JSON
      meta/                    the same manifest, browsable
      episode_0000/
        observation.state      (T, D_state) float32
        action                 (T, D_action) float32
        timestamp              (T,) float64 seconds
        attrs: meta            the episode's single-valued facts, as JSON
      episode_0001/...

The episode order is the group names' order, not the order the groups happen to come out of the file in: ``h5py``
reports a group's members in name order, which is what makes ``episode_0002`` follow ``episode_0010`` in a directory
listing but not here. A dataset has an order and the zero-padded name is it.

A ``.h5`` file is also allowed to be named by its directory, because that is what
:func:`~export.writers.write_dataset` returns the path *from*: given a directory, the one ``.h5`` inside it is the
dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sensetwin.learning.export.dataset import Dataset
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.readers import assemble
from sensetwin.learning.export.writers.hdf5 import IMAGE_PREFIX
from sensetwin.learning.export.sensors import read_hdf5_sensors

__all__ = ["HDF5Reader"]

STATE = "observation.state"
ACTION = "action"
TIMESTAMP = "timestamp"


class HDF5Reader:
    """Reads a dataset written as one HDF5 file."""

    format = "hdf5"

    def file(self, path: str | Path) -> Path:
        """Returns the ``.h5`` file a path names.

        Args:
            path: The file, or a directory holding exactly one.

        Returns:
            The file.

        Raises:
            ExportError: If the path is neither, or a directory holds more than one.
        """
        target = Path(path)
        if target.is_file():
            return target
        if target.is_dir():
            files = sorted(target.glob("*.h5"))
            if len(files) == 1:
                return files[0]
            if not files:
                raise ExportError("hdf5", f"{target} holds no .h5 file")
            raise ExportError("hdf5", f"{target} holds {len(files)} .h5 files; name one of them")
        raise ExportError("hdf5", f"{target} does not exist")

    def manifest(self, path: str | Path) -> dict[str, Any]:
        """Reads the manifest out of the file's root attribute.

        Args:
            path: The dataset's path.

        Returns:
            The stored manifest.

        Raises:
            ExportError: If ``h5py`` is missing or the attribute is not there.
        """
        h5py = _h5py()
        target = self.file(path)
        with h5py.File(target, "r") as handle:
            if "manifest" not in handle.attrs:
                raise ExportError("hdf5", f"{target} has no root 'manifest' attribute")
            return json.loads(handle.attrs["manifest"])

    def read(self, path: str | Path) -> Dataset:
        """Reads every episode.

        Args:
            path: The dataset's path.

        Returns:
            The dataset.

        Raises:
            ExportError: If ``h5py`` is missing, the manifest is absent, or the file holds no episode group.
        """
        h5py = _h5py()
        target = self.file(path)
        with h5py.File(target, "r") as handle:
            if "manifest" not in handle.attrs:
                raise ExportError("hdf5", f"{target} has no root 'manifest' attribute")
            manifest = json.loads(handle.attrs["manifest"])
            names = sorted(name for name in handle.keys() if name.startswith("episode_"))
            if not names:
                raise ExportError("hdf5", f"{target} holds no episode_ group")
            episodes = []
            for name in names:
                group = handle[name]
                missing = [key for key in (STATE, ACTION, TIMESTAMP) if key not in group]
                if missing:
                    raise ExportError("hdf5", f"{target}:{name} is missing {missing}")
                try:
                    index = int(name.rsplit("_", 1)[1])
                except ValueError:
                    raise ExportError(
                        "hdf5", f"{target}:{name} is not named episode_<index>, so its order in the dataset is unknown"
                    ) from None
                episodes.append(
                    {
                        "index": index,
                        "sensed": read_hdf5_sensors(group),
                        "state": group[STATE][()],
                        "action": group[ACTION][()],
                        "timestamp": group[TIMESTAMP][()],
                        "meta": json.loads(group.attrs["meta"]) if "meta" in group.attrs else None,
                        "video": {
                            key[len(IMAGE_PREFIX) :]: group[key][()]
                            for key in sorted(group.keys())
                            if key.startswith(IMAGE_PREFIX)
                        },
                    }
                )
        return assemble(manifest, episodes, path=target)


def _h5py():
    """Imports ``h5py``, naming the package when it is missing.

    Raises:
        ExportError: If ``h5py`` is not importable.
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("format", f"reading hdf5 needs h5py, which is not importable: {exc}") from exc
    return h5py

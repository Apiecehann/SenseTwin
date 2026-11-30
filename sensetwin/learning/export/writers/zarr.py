"""Zarr: chunked arrays and JSON metadata, written by the ``zarr`` package rather than by this module.

Zarr is a format under development - v3 replaced v2's ``.zgroup``/``.zarray``/``.zattrs`` documents with one
``zarr.json`` per node, changed the chunk key, and is still growing (sharding, new codecs) - so none of its layout is
written here. The package that *defines* the format writes it, the way ``h5py`` writes the HDF5 file beside it, and what
is left in this module is the three decisions the format leaves open:

* **one chunk per array.** A chunk is the unit a store is read in, and the unit this framework has is the episode: a
  training script takes an episode at a time, so one chunk per array is that unit exactly. ``chunks=shape`` states it
  rather than leaving it to the library's chunk heuristics, which would pick a target byte size instead.
* **no compression.** ``compressors=None`` stores the array's own bytes in C order, which is why a chunk can be read by
  anything that can read a file. These arrays are float32 and a few hundred kilobytes, so a codec would buy single-digit
  percent and cost the ability to read a chunk without the codec that wrote it.
* **the metadata as attributes.** The manifest on the root group and each episode's facts on its own group, which is
  where the reader - and any other Zarr client - looks for them.

A new store is **Zarr v3**, the package's default: no ``zarr_format`` is passed, because choosing a version is the same
kind of upkeep as writing the layout by hand. Stores written before this change are v2 and still read - the same package
reads both - which is measured in ``tests/export/test_writers.py``: it writes the old layout through the library's own
v2 mode and reads it back with the reader a training script uses.

::

    <root>/
      zarr.json                    attributes: the manifest
      episode_0000/
        zarr.json                  attributes: the episode's single-valued facts
        observation.state/
          zarr.json                dtype, shape, chunks = the whole array, no compressors
          c/0/0                    one chunk, raw little-endian float32
        action/...
        timestamp/...

Writing here is destructive by construction: ``zarr`` in write mode clears its store, and the directory *is* the store.
That is right for a dataset being re-exported over itself and wrong for a directory named by accident, so a directory
that holds files and is not already a store is refused by name instead of cleared.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.learning.export.dataset import Dataset, Row
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.writers import manifest
from sensetwin.learning.export.writers.hdf5 import IMAGE_PREFIX

__all__ = ["ZarrWriter"]

STATE = "observation.state"
ACTION = "action"
_TIMESTAMP = "timestamp"

_MARKERS = ("zarr.json", ".zgroup")
"""What a store looks like on disk: v3 writes a ``zarr.json`` per node, v2 wrote a ``.zgroup`` at each group's root."""


class ZarrWriter:
    """Writes a dataset as a Zarr hierarchy, through the ``zarr`` package."""

    format = "zarr"
    extension = ""
    carries_videos = True
    carries_sensed = True

    def write(self, dataset: Dataset, root: Path) -> Path:
        """Writes the dataset.

        Args:
            dataset: What to write.
            root: Directory to write into; created if missing.

        Returns:
            The dataset directory.

        Raises:
            ExportError: If ``zarr`` is not importable, or the directory holds files and is not a store.
        """
        zarr = _zarr()
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        _refuse_to_replace(root)
        group = zarr.open_group(str(root), mode="w")
        group.attrs["manifest"] = _json(manifest(dataset))
        for row in dataset.rows:
            episode = group.create_group(f"episode_{row.index:04d}")
            episode.attrs["meta"] = _json(row.to_meta())
            _array(episode, STATE, row.state, {"names": list(dataset.state_layout.channel_names)})
            _array(episode, ACTION, row.action, {"names": list(dataset.action_layout.channel_names)})
            _array(episode, _TIMESTAMP, row.timestamp, {"names": None})
            for view, frames in _checked_frames(row, dataset.video_layout).items():
                # uint8 for the same reason HDF5 stores it: it is the renderer's own bytes, so the copy is exact and a
                # client needs no image library to read it (the layout note at the top of this module).
                _array(episode, f"{IMAGE_PREFIX}{view}", frames, {"names": None})
            if row.sensed:
                from sensetwin.learning.export.sensors import write_zarr_sensors
                write_zarr_sensors(episode, row.sensed)
        return root


def _checked_frames(row: Row, layout: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    """Returns one episode's frames, refused unless they are the dataset's own views and sizes.

    The same check the HDF5 writer makes and for the same reason - one array per view is one shape for the whole
    dataset - kept here rather than shared because the two writers are independent of each other by design
    (`export.writers`), and a helper one of them owned would be a coupling with no third caller.

    Args:
        row: The episode.
        layout: View name to ``(height, width)``, from :attr:`~export.dataset.Dataset.video_layout`.

    Returns:
        View name to its ``(T, height, width, 3)`` uint8 frames.

    Raises:
        ExportError: If the episode's views, frame size or frame count differ from what the dataset declares.
    """
    if not layout or not row.video:
        return {}
    held = dict(row.video)
    if sorted(held) != sorted(layout):
        raise ExportError(
            "zarr",
            f"episode {row.index} carries the camera views {sorted(held)} and this dataset's are {sorted(layout)}; a "
            f"dataset's episodes are one set of views",
        )
    frames = {view: np.ascontiguousarray(np.asarray(held[view], dtype=np.uint8)) for view in layout}
    for view, values in frames.items():
        if values.ndim != 4 or values.shape[-1] != 3:
            raise ExportError(
                "zarr",
                f"episode {row.index} holds {view} frames of shape {values.shape}; a frame is (height, width, 3)",
            )
        expected = layout[view]
        if (int(values.shape[1]), int(values.shape[2])) != expected:
            raise ExportError(
                "zarr",
                f"episode {row.index} holds {view} frames of {values.shape[1]}x{values.shape[2]} where this dataset's "
                f"are {expected[0]}x{expected[1]}; one view is one size for the whole dataset",
            )
        if values.shape[0] != row.length:
            raise ExportError(
                "zarr",
                f"episode {row.index} is {row.length} step(s) long and carries {values.shape[0]} {view} frame(s)",
            )
    return frames


def _array(group: Any, name: str, values: np.ndarray, attributes: dict[str, Any]) -> None:
    """Writes one array as a single uncompressed chunk, with its attributes.

    Args:
        group: The episode's group.
        name: Array name, e.g. ``"observation.state"``.
        values: The array, any shape.
        attributes: Contents of the array's attributes, e.g. the channel names.
    """
    data = np.ascontiguousarray(values)
    array = group.create_array(
        name,
        shape=data.shape,
        dtype=data.dtype,
        chunks=data.shape,
        compressors=None,
    )
    array[:] = data
    array.attrs.update(_json(attributes))


def _json(value: Any) -> Any:
    """Returns a value as the JSON a store's attributes hold.

    The attributes are JSON and a recording's facts are not always: a tuple, a numpy scalar or a ``Path`` in
    ``Row.extra`` is refused by the store as it stands (measured), so the value makes the same round trip through
    ``json`` that the hand-written v2 writer applied - which is also what keeps the stored form readable by anything
    that parses JSON rather than by this package alone.

    Args:
        value: Any JSON-able value, or one whose ``str`` is meaningful.

    Returns:
        The value as JSON holds it.
    """
    return json.loads(json.dumps(value, default=str))


def _refuse_to_replace(root: Path) -> None:
    """Refuses a directory that holds files and is not a Zarr store.

    Args:
        root: The dataset directory.

    Raises:
        ExportError: If writing would clear files rather than replace a store.
    """
    if not any(root.iterdir()) or any((root / marker).exists() for marker in _MARKERS):
        return
    raise ExportError(
        "zarr",
        f"{root} holds files and is not a Zarr store, and writing here would clear them; name the dataset directory, "
        f"or empty this one first",
    )


def _zarr():
    """Imports ``zarr``, naming the package when it is missing.

    Raises:
        ExportError: If ``zarr`` is not importable.
    """
    try:
        import zarr
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("format", f"the zarr format needs the zarr package, which is not importable: {exc}") from exc
    return zarr

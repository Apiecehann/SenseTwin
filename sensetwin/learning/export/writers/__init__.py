"""Layer 3 of 3: the file the dataset lands in - HDF5, LeRobot, or Zarr.

The three layers are separate so that this one can be chosen last and changed without touching the other two: a writer
sees a :class:`~export.dataset.Dataset` and nothing else. It does not know what space the channels are in, it does not
know whether the actions are absolute, and it cannot change a number - it stores the metadata the dataset carries and
the arrays it holds.

Adding a format is one module and one registry entry; the shape it satisfies is :mod:`export.interfaces`, which also
says why a format's library is imported inside the method that needs it rather than at import time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sensetwin.learning.export.dataset import Dataset
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.interfaces import DatasetWriter

__all__ = ["WRITERS", "DatasetWriter", "write_dataset", "writer_for"]


def manifest(dataset: Dataset) -> dict[str, Any]:
    """Returns the metadata every writer stores beside the arrays.

    Defined before the registry is built, because the format modules import it while they are being imported.

    Args:
        dataset: The dataset.

    Returns:
        Its :meth:`~export.dataset.Dataset.to_dict`.
    """
    return dataset.to_dict()


def _load() -> dict[str, DatasetWriter]:
    """Builds the registry, importing the three format modules.

    Returns:
        Format name to writer.
    """
    from sensetwin.learning.export.writers.hdf5 import HDF5Writer
    from sensetwin.learning.export.writers.lerobot import LeRobotWriter
    from sensetwin.learning.export.writers.zarr import ZarrWriter

    return {"hdf5": HDF5Writer(), "lerobot": LeRobotWriter(), "zarr": ZarrWriter()}


WRITERS: dict[str, DatasetWriter] = _load()
"""The registered formats, by name. ``sorted(WRITERS)`` is the set a command line offers."""


def writer_for(file_format: str) -> DatasetWriter:
    """Returns the writer for a format.

    Args:
        file_format: Registry name.

    Returns:
        The writer.

    Raises:
        ExportError: If the format is not registered, naming the ones that are.
    """
    try:
        return WRITERS[file_format]
    except KeyError:
        raise ExportError(
            "format", f"unknown file format {file_format!r}; registered: {sorted(WRITERS)}"
        ) from None


def write_dataset(dataset: Dataset, root: str | Path, file_format: str) -> Path:
    """Writes a dataset in one format.

    Args:
        dataset: What to write.
        root: Directory to write into; created if missing.
        file_format: One of :data:`WRITERS`.

    Returns:
        The path written.

    Raises:
        ExportError: If the format is unknown, its library is missing, or the dataset carries camera frames and the
            format cannot hold one - which names :meth:`~export.dataset.Dataset.without_videos` rather than dropping
            them, because a copy that quietly lost its images is a copy nobody can account for.
    """
    path = Path(root)
    writer = writer_for(file_format)
    if dataset.videos and not writer.carries_videos:
        raise ExportError(
            f"format[{file_format}]",
            f"holds arrays of numbers and this dataset carries video for {list(dataset.videos)}; "
            f"`without_videos()` drops them for a copy that says so, and 'lerobot' is the format that keeps them",
        )
    if any(row.sensed for row in dataset.rows) and not getattr(writer, "carries_sensed", False):
        raise ExportError("format", f"{file_format} does not support timestamped sensed arrays; use hdf5")
    path.mkdir(parents=True, exist_ok=True)
    return writer.write(dataset, path)

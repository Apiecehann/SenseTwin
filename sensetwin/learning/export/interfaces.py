"""The two shapes a format plugs into: what a writer is, and what a reader is.

Layer 3 of the export is pluggable in both directions, and these are the contracts it plugs into. A **writer** is handed
a :class:`~export.dataset.Dataset` and a directory and stores it; a **reader** takes a path back to the same dataset.
Both are runtime-checkable protocols, so a format module needs no base class, and this module imports no format.

Two facts about a writer are data rather than behaviour — its registry name and what its written path looks like — and
one is a capability: :attr:`DatasetWriter.carries_videos` says whether the layout can hold camera frames, which a
conversion asks *before* building a dataset for a format.

A format's library is imported **inside** the method that needs it, never at import time, so the exporter is usable
without every format's dependency installed and a missing one produces a message naming the package rather than an
``ImportError`` from three modules away.

The registries that resolve a name to one of these are :mod:`export.writers` and :mod:`export.readers`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from sensetwin.learning.export.dataset import Dataset

__all__ = ["DatasetReader", "DatasetWriter"]


@runtime_checkable
class DatasetWriter(Protocol):
    """A file format the exporter can write."""

    format: ClassVar[str]
    """Registry name, e.g. ``"hdf5"``."""
    extension: ClassVar[str]
    """What the written path looks like: a directory ``""`` or a file ``".h5"``."""
    carries_videos: ClassVar[bool]
    """Whether the format can carry camera frames.

    True for all three registered formats, and the capability is kept rather than dropped because it is still a
    *question* a conversion asks: a format added later need not hold pictures, and the writer refuses a dataset that
    carries frames anyway (:func:`~export.writers.write_dataset`), so a caller cannot end up with a copy that quietly
    lost its images. What differs between the three is the shape the pictures take - LeRobot writes a video per view per
    episode, HDF5 and Zarr write the renderer's own ``(T, H, W, 3)`` uint8 arrays - which is a reader's business and not
    this flag's.
    """

    def write(self, dataset: Dataset, root: Path) -> Path:
        """Writes the dataset.

        Args:
            dataset: What to write.
            root: Directory to write into; created if missing.

        Returns:
            The path written - the file for a single-file format, the directory otherwise.
        """
        ...


@runtime_checkable
class DatasetReader(Protocol):
    """A file format the exporter can read back."""

    format: ClassVar[str]
    """Registry name, e.g. ``"hdf5"``."""

    def read(self, path: Path) -> Dataset:
        """Reads a written dataset.

        Args:
            path: The dataset's path - the file for a single-file format, the directory otherwise.

        Returns:
            The dataset, as the writer received it.
        """
        ...

    def manifest(self, path: Path) -> dict[str, Any]:
        """Reads only the metadata, without the arrays.

        Args:
            path: The dataset's path.

        Returns:
            The manifest the writer stored, as JSON-able data.
        """
        ...

"""HDF5: one group per episode, one dataset per channel, the metadata as JSON attributes.

The layout is the one robotics datasets have converged on (robomimic, ALOHA, UMI's own recordings), for the reason
that makes it worth following: a group per episode means an episode can be read - or opened in ``h5ls`` - without
touching the others, and a *dataset* per channel means the two vectors are contiguous and can be memory-mapped.

::

    <root>.h5
      attrs: manifest          the whole Dataset.to_dict(), as JSON
      meta/                    the same manifest, browsable
      episode_0000/
        observation.state      (T, D_state) float32
        action                 (T, D_action) float32
        timestamp              (T,) float64 seconds
        observation.images.<view>  (T, H, W, 3) uint8, one dataset per recorded view
        attrs: meta            the episode's single-valued facts, as JSON
      episode_0001/...

**The pictures are stored as the renderer's own bytes**, ``(T, H, W, 3)`` uint8, which is what a training script wants
and what an HDF5 client can read with no image library at all: ``read_episode``'s ``observation.images.<view>`` is the
same array :meth:`~export.dataset.Row.video` holds, and it is the only way to keep a frame *exactly* - re-encoding to
JPEG here would be a second lossy hop on frames the recording already paid one for. It is not free: a 30-step episode
of two 480x270 views is 23 MB of pixels against the LeRobot copy's few hundred kilobytes, because that copy is video.

**No compression, deliberately.** These arrays are float32 and a few hundred kilobytes - or, for pictures, the
renderer's bytes - and gzip buys single-digit percent on a continuous trajectory while costing the ability to seek. A
dataset that outgrows that wants chunked storage chosen against a real read pattern, which is a decision for whoever
has the read pattern, not a default.

The array *names* - which joint each column is - travel in the manifest rather than as an HDF5 attribute per array, so
there is one place that says what the columns mean and it is the same place in every format.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensetwin.learning.export.dataset import Dataset, Row
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.writers import manifest

__all__ = ["HDF5Writer", "IMAGE_PREFIX", "read_episode"]

_STATE = "observation.state"
_ACTION = "action"
_TIMESTAMP = "timestamp"

_ARRAYS = (_STATE, _ACTION, _TIMESTAMP)
"""The three keys every episode carries, in the order they are written [-]."""

IMAGE_PREFIX = "observation.images."
"""The key an episode's pictures are stored under, one dataset per view ``observation.images.<view>`` [-].

LeRobot's own feature name for a camera column, spelled the same here on purpose: the two formats describe the same
views of the same dataset, and a training script that moves between them should not have to learn a second name for the
same picture.
"""


def image_name(view: str) -> str:
    """Returns the key one view's frames are stored under.

    Args:
        view: Camera view name, e.g. ``wrist``.

    Returns:
        The key under the episode's group.
    """
    return f"{IMAGE_PREFIX}{view}"


class HDF5Writer:
    """Writes a dataset as one HDF5 file."""

    format = "hdf5"
    extension = ".h5"
    carries_videos = True
    carries_sensed = True

    def write(self, dataset: Dataset, root: Path, *, image_compression: str | None = None) -> Path:
        """Writes the dataset.

        Args:
            dataset: What to write.
            root: Directory to write into; created if missing.

        Returns:
            The path of the ``.h5`` file.

        Raises:
            ExportError: If ``h5py`` is not importable, or an episode's frames are not the size and the views the rest
                of the dataset's are - a group per episode can hold any shape, and a directory of mismatched episodes is
                one a training script discovers one episode at a time.
        """
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ExportError("format", f"the hdf5 format needs h5py, which is not importable: {exc}") from exc

        layout = dataset.video_layout
        path = root / f"{dataset.robot.name}.h5"
        with h5py.File(path, "w") as handle:
            handle.attrs["manifest"] = json.dumps(manifest(dataset), sort_keys=True)
            meta = handle.create_group("meta")
            meta.attrs["manifest"] = json.dumps(manifest(dataset), sort_keys=True)
            for row in dataset.rows:
                group = handle.create_group(f"episode_{row.index:04d}")
                group.create_dataset(_STATE, data=row.state, dtype="float32")
                group.create_dataset(_ACTION, data=row.action, dtype="float32")
                group.create_dataset(_TIMESTAMP, data=row.timestamp, dtype="float64")
                for view, frames in _checked_frames(dataset, row, layout).items():
                    if image_compression and frames.ndim == 4 and frames.shape[0] > 0:
                        group.create_dataset(
                            image_name(view),
                            data=frames,
                            dtype="uint8",
                            chunks=(1, frames.shape[1], frames.shape[2], frames.shape[3]),
                            compression=str(image_compression),
                        )
                    else:
                        group.create_dataset(image_name(view), data=frames, dtype="uint8")
                from sensetwin.learning.export.sensors import write_hdf5_sensors
                write_hdf5_sensors(group, row.sensed)
                group.attrs["meta"] = json.dumps(row.to_meta(), sort_keys=True)
        return path


def _checked_frames(dataset: Dataset, row: Row, layout: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    """Returns one episode's frames, refused unless they are the dataset's own views and sizes.

    A format that writes one dataset per view per episode cannot store an episode that carries a different set: the
    reader would find a view missing from some episode and no way to tell whether it was never recorded or lost here.

    Args:
        dataset: The dataset being written, for the message.
        row: The episode.
        layout: View name to ``(height, width)``, from :attr:`~export.dataset.Dataset.video_layout`.

    Returns:
        View name to its ``(T, height, width, 3)`` uint8 frames.

    Raises:
        ExportError: If the episode's views or frame size differ from the dataset's.
    """
    if not layout or not row.video:
        return {}
    held = dict(row.video)
    absent = sorted(set(layout) - set(held))
    extra = sorted(set(held) - set(layout))
    if absent or extra:
        raise ExportError(
            "hdf5",
            f"episode {row.index} carries the camera views {sorted(held)} and this dataset's are {sorted(layout)}"
            + (f"; missing {absent}" if absent else "")
            + (f"; unexpected {extra}" if extra else ""),
        )
    frames = {
        view: np.ascontiguousarray(np.asarray(held[view], dtype=np.uint8)) for view in layout
    }
    for view, values in frames.items():
        if values.ndim != 4 or values.shape[-1] != 3:
            raise ExportError(
                "hdf5",
                f"episode {row.index} holds {view} frames of shape {values.shape}; a frame is "
                f"(height, width, 3) and an episode's are (steps, height, width, 3)",
            )
        expected = layout[view]
        if (int(values.shape[1]), int(values.shape[2])) != expected:
            raise ExportError(
                "hdf5",
                f"episode {row.index} holds {view} frames of {values.shape[1]}x{values.shape[2]} where this dataset's "
                f"are {expected[0]}x{expected[1]}; one view is one size for the whole dataset",
            )
        if values.shape[0] != row.length:
            raise ExportError(
                "hdf5",
                f"episode {row.index} is {row.length} step(s) long and carries {values.shape[0]} {view} frame(s); a "
                f"dataset's pictures are one per step of the episode they belong to",
            )
    return frames


def read_episode(path: str | Path, index: int) -> tuple[dict[str, object], dict[str, object]]:
    """Reads one episode back.

    The check instrument rather than part of the exporter: a file format is only as good as a reader that was not
    written by the same code path, and this one goes through ``h5py`` the way any other consumer would. The pictures
    come back under their own keys, as the ``(steps, height, width, 3)`` uint8 arrays the renderer produced.

    Args:
        path: The ``.h5`` file.
        index: Episode index.

    Returns:
        The manifest and the episode's ``{name: array}``, whose keys are the three arrays plus one
        ``observation.images.<view>`` per camera view the episode carries.

    Raises:
        ExportError: If ``h5py`` is missing or the group is not there.
    """
    import h5py

    with h5py.File(Path(path), "r") as handle:
        name = f"episode_{index:04d}"
        if name not in handle:
            raise ExportError("hdf5", f"{path} has no group {name!r}; it holds {sorted(handle.keys())}")
        group = handle[name]
        keys = (*_ARRAYS, *sorted(key for key in group.keys() if key.startswith(IMAGE_PREFIX)))
        arrays = {key: group[key][()] for key in keys}
        episode_meta = json.loads(group.attrs["meta"])
        return json.loads(handle.attrs["manifest"]), {"arrays": arrays, "meta": episode_meta}

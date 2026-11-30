"""LeRobot: parquet data chunks plus the JSON metadata sidecar a LeRobot dataset is defined by.

LeRobot's format is the one a training script reads, so this writer implements its **v2.0 layout** and declares the
subset it implements rather than approximating it:

::

    <root>/
      meta/info.json          codebase_version, fps, features (dtype/shape/names per column), paths, counts
      meta/tasks.jsonl        one {"task_index", "task"} per distinct task
      meta/episodes.jsonl     one {"episode_index", "tasks", "length"} per episode
      meta/stats.json         per-feature mean/std/min/max/count over every frame
      meta/open_scaling_law.json          the manifest, the same one the other two formats carry
      meta/open_scaling_law_episodes.jsonl  one line per episode: the per-episode facts
      data/chunk-000/episode_000000.parquet
      videos/chunk-000/observation.images.<view>/episode_000000.mp4   one per view per episode

What is *not* here, and why: no ``episodes_stats.jsonl``, because that file is v2.1 and later; no ``meta/`` file for the
simulator's own provenance, because ``source`` in the manifest carries it and LeRobot has no key for it.

**This is the one format that carries pictures.** ``videos/`` and an ``observation.images.<view>`` feature are LeRobot's
own layout, and the other two writers hold arrays of numbers and have no key for a frame
(:attr:`export.writers.DatasetWriter.carries_videos`); a conversion asks before building a dataset for a format, and
:func:`export.writers.write_dataset` refuses a dataset that carries video into one that cannot hold it, naming
``Dataset.without_videos()`` rather than dropping the frames quietly. Frames are written **one mp4 per view per
episode**, which is the layout's own rule and not a choice: a reader of a LeRobot dataset finds a camera's frames by
naming the episode.

**The per-episode facts get their own file** because LeRobot's v2.0 metadata has no room for them: ``episodes.jsonl``
holds ``episode_index``, ``tasks`` and ``length``, and a run's episodes also carry whether the task succeeded and
whatever else the recorder attached. HDF5 keeps those in each group's ``meta`` attribute and Zarr in each group's
``.zattrs``; this is the same information in this format's idiom, which is what makes a round trip through any of the
three copies return the same dataset rather than one that has quietly lost the outcome of every episode.

The two vector columns are stored as **fixed-size lists**, not as LeRobot 2.0's variable-length ones. Both are read by
the same code and the fixed-size form is the one that states the dimension in the file itself; the ``features`` block
declares the shape either way, so a reader that trusts the metadata sees no difference. This was verified by reading
the parquet back with pyarrow and re-deriving the metadata - **not** against an installed ``lerobot``, which is not in
this environment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensetwin.learning.export.dataset import Dataset, Row
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.writers import manifest

__all__ = ["LeRobotWriter", "read_episode", "read_info", "video_file", "video_key", "view_of"]

STATE = "observation.state"
ACTION = "action"
EPISODE_META = "meta/open_scaling_law_episodes.jsonl"
"""Where this writer puts the per-episode facts LeRobot's own metadata has no room for."""
_CHUNK_SIZE = 1000
_CODEBASE_VERSION = "v2.0"


class LeRobotWriter:
    """Writes a dataset as a LeRobot v2.0 directory."""

    format = "lerobot"
    extension = ""
    carries_videos = True

    def write(self, dataset: Dataset, root: Path) -> Path:
        """Writes the dataset.

        Args:
            dataset: What to write.
            root: Directory to write into; created if missing.

        Returns:
            The dataset directory.

        Raises:
            ExportError: If ``pyarrow`` is not importable, or an episode's frames are not the shape the first episode
                with a video declared - a format writes one video per view, so a dataset's videos are one size.
        """
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ExportError("format", f"the lerobot format needs pyarrow, which is not importable: {exc}") from exc

        root = Path(root)
        (root / "meta").mkdir(parents=True, exist_ok=True)
        data = root / "data" / "chunk-000"
        data.mkdir(parents=True, exist_ok=True)

        for row in dataset.rows:
            pq.write_table(_table(pa, dataset, row), data / f"episode_{row.index:06d}.parquet")

        _write_videos(dataset, root, fps=float(dataset.fps))

        (root / "meta" / "info.json").write_text(
            json.dumps(_info(dataset), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (root / "meta" / "tasks.jsonl").write_text(
            "\n".join(
                json.dumps({"task_index": index, "task": task}, sort_keys=True)
                for index, task in enumerate(dataset.tasks)
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "meta" / "episodes.jsonl").write_text(
            "\n".join(
                json.dumps({"episode_index": row.index, "tasks": [row.task], "length": row.length}, sort_keys=True)
                for row in dataset.rows
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "meta" / "stats.json").write_text(
            json.dumps(_stats(dataset), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # The framework's own manifest lives beside LeRobot's metadata, under a name LeRobot does not use, so that a
        # reader of either finds what it expects and neither has to be reconstructed from the other.
        (root / "meta" / "open_scaling_law.json").write_text(
            json.dumps(manifest(dataset), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (root / EPISODE_META).write_text(
            "\n".join(json.dumps(row.to_meta(), sort_keys=True) for row in dataset.rows) + "\n",
            encoding="utf-8",
        )
        return root


def _table(pa, dataset: Dataset, row: Row):
    """Builds one episode's arrow table.

    Args:
        pa: The ``pyarrow`` module.
        dataset: The dataset, for the column dimensions.
        row: The episode.

    Returns:
        An arrow table with LeRobot's columns.
    """
    length = row.length
    task_index = dataset.task_index(row.task)
    return pa.table(
        {
            STATE: pa.FixedSizeListArray.from_arrays(
                pa.array(row.state.reshape(-1), type=pa.float32()), dataset.state_dim
            ),
            ACTION: pa.FixedSizeListArray.from_arrays(
                pa.array(row.action.reshape(-1), type=pa.float32()), dataset.action_dim
            ),
            "timestamp": pa.array(row.timestamp.astype(np.float32), type=pa.float32()),
            "frame_index": pa.array(np.arange(length, dtype=np.int64), type=pa.int64()),
            "episode_index": pa.array(np.full(length, row.index, dtype=np.int64), type=pa.int64()),
            "index": pa.array(np.arange(length, dtype=np.int64) + row.index * length, type=pa.int64()),
            "task_index": pa.array(np.full(length, task_index, dtype=np.int64), type=pa.int64()),
        }
    )


def _vector_feature(names: tuple[str, ...]) -> dict[str, object]:
    """Builds a LeRobot feature entry for a vector column, from its one-name-per-channel list."""
    return {"dtype": "float32", "shape": [len(names)], "names": list(names), "video_info": None}


def video_key(view: str) -> str:
    """Returns the LeRobot feature and directory name of one camera view.

    Args:
        view: View name, as the task declared it.

    Returns:
        ``observation.images.<view>``, which is LeRobot's own naming for a camera column.
    """
    return f"observation.images.{view}"


def view_of(key: str) -> str:
    """Returns the view a LeRobot video key names.

    Args:
        key: A :func:`video_key` name.

    Returns:
        The view.

    Raises:
        ExportError: If the key is not one this writer wrote.
    """
    prefix = "observation.images."
    if not key.startswith(prefix) or len(key) == len(prefix):
        raise ExportError("lerobot", f"{key!r} is not a camera column this writer wrote")
    return key[len(prefix) :]


def _video_feature(size: tuple[int, int], fps: float) -> dict[str, object]:
    """Builds a LeRobot feature entry for one camera column.

    Args:
        size: Frame size as ``(height, width)``.
        fps: Frame rate the video is stamped with [Hz].

    Returns:
        The feature entry, in LeRobot's ``dtype: "video"`` idiom.
    """
    return {
        "dtype": "video",
        "shape": [int(size[0]), int(size[1]), 3],
        "names": ["height", "width", "channels"],
        "video_info": {
            "video.fps": float(fps),
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        },
    }


def _info(dataset: Dataset) -> dict[str, object]:
    """Builds ``meta/info.json``."""
    scalar = [
        ("timestamp", "float32"),
        ("frame_index", "int64"),
        ("episode_index", "int64"),
        ("index", "int64"),
        ("task_index", "int64"),
    ]
    features: dict[str, object] = {
        STATE: _vector_feature(dataset.state_layout.channel_names),
        ACTION: _vector_feature(dataset.action_layout.channel_names),
    }
    for name, dtype in scalar:
        features[name] = {"dtype": dtype, "shape": [1], "names": None, "video_info": None}
    for view, size in dataset.video_layout.items():
        features[video_key(view)] = _video_feature(size, float(dataset.fps))
    return {
        "codebase_version": _CODEBASE_VERSION,
        "robot_type": dataset.robot.name,
        "total_episodes": dataset.num_episodes,
        "total_frames": dataset.num_frames,
        "total_tasks": len(dataset.tasks),
        "total_videos": dataset.num_videos,
        "total_chunks": 1,
        "chunks_size": _CHUNK_SIZE,
        "fps": float(dataset.fps),
        "splits": {"train": f"0:{dataset.num_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def video_file(root: str | Path, view: str, episode: int) -> Path:
    """Returns where one episode's video of one view is written.

    Args:
        root: The dataset directory.
        view: Camera view name.
        episode: Episode index [-].

    Returns:
        The file's path, whether or not it exists.
    """
    return Path(root) / "videos" / "chunk-000" / video_key(view) / f"episode_{episode:06d}.mp4"


def _write_videos(dataset: Dataset, root: Path, *, fps: float) -> None:
    """Writes one mp4 per view per episode that carries frames.

    The codec setting is :func:`visualization.video._mp4_writer`'s and it is load-bearing in the same way: imageio's
    default takes every frame up to a multiple of 16 and **resamples** it, which would write a 480x270 camera's frames
    as 480x272 of a slightly different picture. One file per view per episode is LeRobot's layout, not a choice.

    Args:
        dataset: The dataset.
        root: The dataset directory.
        fps: Rate to stamp the videos with [Hz].

    Raises:
        ExportError: If an episode's frames disagree with the first video-carrying episode about which views there are
            or how big a frame is, or if the video library is missing.
    """
    sizes = dataset.video_layout
    if not sizes:
        return
    try:
        import imageio.v2 as imageio
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("format", f"writing video needs imageio, which is not importable: {exc}") from exc
    for row in dataset.rows:
        if not row.video:
            raise ExportError(
                f"episode[{row.index}].video",
                f"is absent where episode {dataset.rows[0].index} carries video; a format writes one video per view per "
                f"episode, and a dataset whose episodes disagree about that cannot be read",
            )
        if tuple(row.video) != tuple(sizes):
            raise ExportError(
                f"episode[{row.index}].video",
                f"holds {sorted(row.video)} where the dataset's views are {sorted(sizes)}",
            )
        for view, frames in row.video.items():
            array = np.asarray(frames)
            if (int(array.shape[1]), int(array.shape[2])) != sizes[view]:
                raise ExportError(
                    f"episode[{row.index}].video[{view}]",
                    f"is {tuple(array.shape[1:3])} where the dataset's {view} frames are {sizes[view]}",
                )
            path = video_file(root, view, row.index)
            path.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(str(path), fps=float(fps), macro_block_size=1) as writer:
                for frame in array:
                    writer.append_data(frame)


def _stats(dataset: Dataset) -> dict[str, object]:
    """Builds ``meta/stats.json`` over every frame of every episode.

    The per-channel layout of ``state`` and ``action`` follows LeRobot: one number per channel, and ``count`` as a
    one-element list holding the number of frames the statistics were taken over.
    """
    state = np.concatenate([row.state for row in dataset.rows], axis=0)
    action = np.concatenate([row.action for row in dataset.rows], axis=0)
    out = {"action": _column_stats(action), STATE: _column_stats(state)}
    for name, row_of in (
        ("timestamp", [row.timestamp for row in dataset.rows]),
        ("frame_index", [np.arange(row.length, dtype=np.float64) for row in dataset.rows]),
        ("episode_index", [np.full(row.length, row.index, dtype=np.float64) for row in dataset.rows]),
        ("task_index", [np.full(row.length, dataset.task_index(row.task), dtype=np.float64) for row in dataset.rows]),
    ):
        out[name] = _column_stats(np.concatenate(row_of, axis=0).reshape(-1, 1))
    return out


def _column_stats(values: np.ndarray) -> dict[str, object]:
    """Returns LeRobot's per-feature statistics for a ``(frames, channels)`` array."""
    return {
        "mean": values.mean(axis=0).astype(float).tolist(),
        "std": values.std(axis=0).astype(float).tolist(),
        "min": values.min(axis=0).astype(float).tolist(),
        "max": values.max(axis=0).astype(float).tolist(),
        "count": [int(values.shape[0])],
    }


def read_info(root: str | Path) -> dict[str, object]:
    """Reads ``meta/info.json``.

    Args:
        root: The dataset directory.

    Returns:
        The parsed metadata.
    """
    return json.loads((Path(root) / "meta" / "info.json").read_text(encoding="utf-8"))


def read_episode(root: str | Path, index: int) -> dict[str, np.ndarray]:
    """Reads one episode's parquet chunk back, through pyarrow.

    The check instrument: pyarrow is not the code that wrote the file, so a table it cannot parse is a real failure
    rather than a symmetry.

    Args:
        root: The dataset directory.
        index: Episode index.

    Returns:
        Column name to ``(T, ...)`` array.

    Raises:
        ExportError: If ``pyarrow`` is missing.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("format", f"reading lerobot needs pyarrow, which is not importable: {exc}") from exc

    table = pq.read_table(Path(root) / "data" / "chunk-000" / f"episode_{index:06d}.parquet")
    out: dict[str, np.ndarray] = {}
    for name in table.column_names:
        column = table.column(name).combine_chunks()
        if hasattr(column, "flatten"):
            flat = np.asarray(column.flatten().to_numpy(zero_copy_only=False))
            out[name] = flat.reshape(len(column), -1)
        else:
            out[name] = np.asarray(column.to_numpy(zero_copy_only=False)).reshape(-1, 1)
    return out

"""Reading the LeRobot copy: parquet chunks for the arrays, JSON sidecars for everything else.

This reads the layout :mod:`export.writers.lerobot` writes, and it reads **our own** metadata files rather than
reconstructing them from LeRobot's. The distinction is worth stating, because it is the one place a reader of this
format has to be specific: ``meta/open_scaling_law.json`` is the manifest and ``meta/open_scaling_law_episodes.jsonl``
is the per-episode facts (whether the task succeeded, and whatever else the recorder attached), and LeRobot's own v2.0
metadata has no room for either - ``info.json`` declares the features, not the space they are in, and
``episodes.jsonl`` carries a length and a task but not an outcome.

So this is "read back a dataset this exporter wrote", not "import any LeRobot dataset". The arrays and the frame-level
columns are LeRobot's - verified against ``pyarrow``, which is not the code that wrote them - and everything the
exporter adds is in files LeRobot does not use.

Timestamps are float32 in a LeRobot copy, by that format's convention, so they come back widened to float64 and one
float32 rounding away from what was recorded: 2.782e-08 s for the second-scale timestamps this task produces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sensetwin.learning.export.dataset import Dataset
from sensetwin.learning.export.episode import ExportError
from sensetwin.learning.export.readers import assemble
from sensetwin.learning.export.writers.lerobot import EPISODE_META, STATE, ACTION, read_info, video_file, video_key, view_of

__all__ = ["LeRobotReader"]


class LeRobotReader:
    """Reads a dataset written as a LeRobot v2.0 directory."""

    format = "lerobot"

    def root(self, path: str | Path) -> Path:
        """Returns the dataset directory a path names.

        Args:
            path: The directory.

        Returns:
            The directory.

        Raises:
            ExportError: If it does not exist or holds no ``meta/info.json``.
        """
        target = Path(path)
        if not (target / "meta" / "info.json").exists():
            raise ExportError("lerobot", f"{target} has no meta/info.json, so it is not a LeRobot dataset")
        return target

    def manifest(self, path: str | Path) -> dict[str, Any]:
        """Reads the manifest the writer stored beside LeRobot's metadata.

        Args:
            path: The dataset directory.

        Returns:
            The stored manifest.

        Raises:
            ExportError: If the file is not there.
        """
        target = self.root(path) / "meta" / "open_scaling_law.json"
        if not target.exists():
            raise ExportError(
                "lerobot",
                f"{target.parent} holds LeRobot metadata but no open_scaling_law.json, so it is not a dataset this "
                f"exporter wrote; the manifest is what says which space and representation the actions are in",
            )
        return json.loads(target.read_text(encoding="utf-8"))

    def read(self, path: str | Path) -> Dataset:
        """Reads every episode.

        Args:
            path: The dataset directory.

        Returns:
            The dataset.

        Raises:
            ExportError: If ``pyarrow`` is missing, the manifest is absent, or an episode chunk is missing.
        """
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ExportError("format", f"reading lerobot needs pyarrow, which is not importable: {exc}") from exc

        root = self.root(path)
        manifest = self.manifest(root)
        chunks = sorted((root / "data").glob("chunk-*/episode_*.parquet"))
        if not chunks:
            raise ExportError("lerobot", f"{root} holds no data/chunk-*/episode_*.parquet")
        meta = _episode_meta(root)
        views = _declared_views(root)

        episodes = []
        for chunk in chunks:
            index = int(chunk.stem.rsplit("_", 1)[1])
            columns = _columns(pq.read_table(chunk))
            missing = [key for key in (STATE, ACTION, "timestamp") if key not in columns]
            if missing:
                raise ExportError("lerobot", f"{chunk} is missing the column(s) {missing}")
            episodes.append(
                {
                    "index": index,
                    "state": columns[STATE],
                    "action": columns[ACTION],
                    "timestamp": columns["timestamp"].reshape(-1),
                    "meta": meta.get(index),
                    "video": _read_videos(root, views, index) if views else None,
                }
            )
        return assemble(manifest, episodes, path=root)


def _declared_views(root: Path) -> tuple[str, ...]:
    """Returns the camera views ``meta/info.json`` declares, in the order it declares them.

    Read out of LeRobot's own metadata rather than out of the exporter's manifest, because that is where a LeRobot
    dataset says what its columns are — and a copy written before this writer carried pictures has none.

    Args:
        root: The dataset directory.

    Returns:
        The view names, empty for a dataset of numbers.

    Raises:
        ExportError: If a video feature is named something this writer would not have written.
    """
    features = read_info(root).get("features") or {}
    views = []
    for key, entry in features.items():
        if isinstance(entry, dict) and entry.get("dtype") == "video":
            views.append(view_of(str(key)))
    return tuple(views)


def _read_videos(root: Path, views: tuple[str, ...], index: int) -> dict[str, np.ndarray]:
    """Reads one episode's videos back, one entry per view.

    Decoded rather than copied: a video is a lossy encoding of the frames, so what comes back is one codec away from
    what went in — measured at a mean of **1.4 of 255** per pixel on a rendered frame, which is the codec's business and
    not the recording's.

    Args:
        root: The dataset directory.
        views: The views to read.
        index: Episode index [-].

    Returns:
        View name to ``(T, H, W, 3)`` uint8 frames.

    Raises:
        ExportError: If a declared video file is missing, or the video library is not importable.
    """
    try:
        import imageio.v2 as imageio
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ExportError("format", f"reading video needs imageio, which is not importable: {exc}") from exc
    out: dict[str, np.ndarray] = {}
    for view in views:
        path = video_file(root, view, index)
        if not path.exists():
            raise ExportError(
                "lerobot",
                f"{path} is declared as {video_key(view)!r} in meta/info.json and is not there; a LeRobot dataset "
                f"names its videos by episode, so a missing one is a dataset with a hole in it",
            )
        frames = imageio.mimread(str(path))
        out[view] = np.asarray(frames)[..., :3].astype(np.uint8)
    return out


def _episode_meta(root: Path) -> dict[int, dict[str, Any]]:
    """Reads the per-episode facts, keyed by episode index.

    Args:
        root: The dataset directory.

    Returns:
        Episode index to the stored ``meta``, empty when the file is not there - a dataset written by an earlier
        version of this writer, which then reads back with the facts LeRobot's own metadata can supply and no others.
    """
    path = root / EPISODE_META
    if not path.exists():
        return {}
    out: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            payload = json.loads(line)
            out[int(payload["index"])] = payload
    return out


def _columns(table) -> dict[str, np.ndarray]:
    """Turns an arrow table into ``{column: array}``, flattening the fixed-size list columns.

    A fixed-size list column arrives as one nested column; ``flatten`` gives its ``T * D`` values and the row count
    gives back the two dimensions. Everything else is a frame-level scalar column and comes back as ``(T, 1)`` so the
    caller does not have to know which of the two it is holding.

    Args:
        table: The arrow table.

    Returns:
        Column name to array.
    """
    out: dict[str, np.ndarray] = {}
    for name in table.column_names:
        column = table.column(name).combine_chunks()
        if hasattr(column, "flatten"):
            flat = np.asarray(column.flatten().to_numpy(zero_copy_only=False))
            out[name] = flat.reshape(len(column), -1)
        else:
            out[name] = np.asarray(column.to_numpy(zero_copy_only=False)).reshape(-1, 1)
    return out

"""The same three layers, read back: a dataset on disk, rebuilt into the container the writers take.

Writing and reading are deliberately *two* modules rather than one symmetric pair, because a format is only as good as
the reader that agrees with it. The writers' ``read_episode`` helpers are check instruments - they exist so a test can
look at a file without going through the code that wrote it - while this package is the reader a *training script*
uses: it turns any of the three formats into the :class:`~export.dataset.Dataset` the exporter would have written, so
that what a policy trains on is stated in the exporter's own vocabulary (the channel names, the layout, the space, the
representation) rather than in one file format's.

Two things make that a claim rather than a hope:

* **The manifest is the contract.** Every format stores :meth:`~export.dataset.Dataset.to_dict` beside its arrays, so a
  reader takes the robot, the space, the representation, the chunk length, the channel layouts, the task list and the
  measured reconstruction from the file itself. Nothing is passed in, and nothing is guessed from an array's width:
  a 9-wide state vector is not enough to know it is seven joints and two fingers.
* **A full round trip is asserted per format.** ``read_dataset(write_dataset(dataset, root, fmt), fmt)`` returns the
  same dataset - the same rows, the same arrays, the same metadata - for all three formats, and the one field that
  cannot be identical is named rather than hidden: LeRobot stores ``timestamp`` as float32, so its copy of a float64
  timestamp survives to 2.782e-08 s. See ``docs/10-export`` §8.

The file format is the reader's only argument that is not a path, and it can be omitted: :func:`sniff` recognizes a
written dataset from what is in the directory, so a caller that has a path does not have to remember which of the three
layers last wrote it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from sensetwin.learning.export.dataset import Dataset, Row
from sensetwin.learning.export.episode import ExportError, RobotSpec
from sensetwin.learning.export.interfaces import DatasetReader
from sensetwin.learning.export.representations import ActionRepresentation
from sensetwin.learning.export.spaces import ActionSpace, ChannelKind, ChannelLayout

__all__ = [
    "READERS",
    "DatasetReader",
    "assemble",
    "read_dataset",
    "read_manifest",
    "reader_for",
    "sniff",
]

_META_KEYS = ("index", "length", "success", "task")
"""The per-episode facts :meth:`~export.dataset.Row.to_meta` states by name; everything else in a stored ``meta`` is
``Row.extra``, and this list is what keeps the two apart on the way back in."""


def _layout(payload: Mapping[str, Any]) -> ChannelLayout:
    """Rebuilds a channel layout from its stored form.

    The stored form carries each block's ``width`` and ``offset`` as well, and those are ignored: they are *derived*
    from the channel lists, so a file whose offsets disagreed with its channels would describe a layout that cannot
    exist, and :class:`~export.spaces.ChannelLayout` refuses to build one.

    Args:
        payload: A :meth:`~export.spaces.ChannelLayout.to_dict` payload.

    Returns:
        The layout.

    Raises:
        ExportError: If the payload has no blocks, or a block has no name or no channels.
    """
    blocks = list(payload.get("blocks", []))
    if not blocks:
        raise ExportError("manifest", "the stored layout has no blocks, so nothing says what the channels are")
    triples: list[tuple[str, ChannelKind, tuple[str, ...]]] = []
    for block in blocks:
        channels = tuple(str(name) for name in block.get("channels", ()))
        if not channels:
            raise ExportError("manifest", f"stored block {block.get('name')!r} names no channels")
        try:
            kind = ChannelKind(str(block["kind"]))
        except (KeyError, ValueError) as exc:
            raise ExportError("manifest", f"stored block {block.get('name')!r} has no usable kind: {exc}") from exc
        triples.append((str(block["name"]), kind, channels))
    return ChannelLayout.of(triples)


def assemble(manifest: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]], *, path: str | Path) -> Dataset:
    """Rebuilds a dataset from a stored manifest and its episodes' arrays.

    The single place the three formats' readers meet, so that "what a dataset is" is decided once. What it checks is
    what a corrupt or hand-edited file would get wrong: an array whose width does not match the layout the manifest
    declares, an episode whose channels disagree about how many steps they hold, and a stored ``length`` that is not
    the length of the arrays beside it. None of those are recoverable and all of them would otherwise surface as a
    shape error several layers into a training run.

    Args:
        manifest: The stored :meth:`~export.dataset.Dataset.to_dict` payload.
        episodes: One mapping per episode, with ``index``, ``state``, ``action``, ``timestamp`` and ``meta`` keys, and
            an optional ``video`` mapping of view to that episode's frames.
        path: Where the dataset was read from, for the error messages.

    Returns:
        The dataset.

    Raises:
        ExportError: If the manifest is missing something it needs, or an array does not fit it.
    """
    missing = [key for key in ("robot", "space", "representation", "state", "action", "fps") if key not in manifest]
    if missing:
        raise ExportError("manifest", f"{path} does not carry {missing}; it is not a dataset this exporter wrote")
    robot = RobotSpec.from_dict(manifest["robot"])
    state_layout = _layout(manifest["state"])
    action_layout = _layout(manifest["action"])
    try:
        space = ActionSpace(str(manifest["space"]))
        representation = ActionRepresentation(str(manifest["representation"]))
    except ValueError as exc:
        raise ExportError("manifest", f"{path} names a space or representation this code does not know: {exc}") from exc

    rows: list[Row] = []
    for episode in episodes:
        index = int(episode["index"])
        state = np.asarray(episode["state"], dtype=np.float32)
        action = np.asarray(episode["action"], dtype=np.float32)
        # Widened to the container's dtype rather than left as the file's: LeRobot stores float32 seconds, and this is
        # where that rounding becomes visible instead of turning into a dtype mismatch further down.
        timestamp = np.asarray(episode["timestamp"], dtype=np.float64)
        meta = dict(episode.get("meta") or {})
        if state.ndim != 2 or action.ndim != 2:
            raise ExportError(f"episode[{index}]", f"state and action are (T, D), got {state.shape} and {action.shape}")
        if state.shape[1] != state_layout.dimension:
            raise ExportError(
                f"episode[{index}].state",
                f"is {state.shape[1]} wide where the manifest describes {state_layout.dimension}",
            )
        if action.shape[1] != action_layout.dimension:
            raise ExportError(
                f"episode[{index}].action",
                f"is {action.shape[1]} wide where the manifest describes {action_layout.dimension}",
            )
        steps = {state.shape[0], action.shape[0], timestamp.shape[0]}
        if "length" in meta:
            steps.add(int(meta["length"]))
        video = episode.get("video") or None
        if video:
            steps.update(len(frames) for frames in video.values())
        if len(steps) != 1:
            raise ExportError(
                f"episode[{index}]",
                f"its channels disagree about the number of steps: {sorted(steps)}; the recording and the file's own "
                f"metadata must agree",
            )
        rows.append(
            Row(
                index=index,
                state=state,
                action=action,
                timestamp=timestamp,
                success=bool(meta.get("success", False)),
                task=str(meta.get("task", "")),
                length=int(state.shape[0]),
                extra={key: value for key, value in meta.items() if key not in _META_KEYS},
                video={str(view): np.asarray(frames) for view, frames in video.items()} if video else None,
                sensed=dict(episode.get("sensed", {})),
            )
        )
    if not rows:
        raise ExportError("episodes", f"{path} holds no episodes")

    tasks = [str(name) for name in manifest.get("tasks", [])]
    for row in rows:
        if row.task and row.task not in tasks:
            tasks.append(row.task)
    source_doc = dict(manifest.get("source", {}))
    if "observation_phase" in manifest or "sim2real_contract" in manifest:
        obs_phase = manifest.get("observation_phase") or (manifest.get("sim2real_contract") or {}).get(
            "observation_phase"
        )
        if obs_phase and "observation_phase" not in source_doc:
            source_doc["observation_phase"] = str(obs_phase)

    return Dataset(
        robot=robot,
        space=space,
        representation=representation,
        chunk_size=int(manifest.get("chunk_size", 1)),
        rows=tuple(rows),
        state_layout=state_layout,
        action_layout=action_layout,
        fps=float(manifest["fps"]),
        tasks=tuple(tasks),
        reconstruction={key: float(value) for key, value in manifest.get("reconstruction", {}).items()},
        source=source_doc,
    )


def _load() -> dict[str, DatasetReader]:
    """Builds the registry, importing the three format modules.

    Returns:
        Format name to reader.
    """
    from sensetwin.learning.export.readers.hdf5 import HDF5Reader
    from sensetwin.learning.export.readers.lerobot import LeRobotReader
    from sensetwin.learning.export.readers.zarr import ZarrReader

    return {"hdf5": HDF5Reader(), "lerobot": LeRobotReader(), "zarr": ZarrReader()}


READERS: dict[str, DatasetReader] = _load()
"""The registered formats, by name. The same three names as :data:`export.writers.WRITERS`, and a test asserts it."""


def reader_for(file_format: str) -> DatasetReader:
    """Returns the reader for a format.

    Args:
        file_format: Registry name.

    Returns:
        The reader.

    Raises:
        ExportError: If the format is not registered, naming the ones that are.
    """
    try:
        return READERS[file_format]
    except KeyError:
        raise ExportError("format", f"unknown file format {file_format!r}; registered: {sorted(READERS)}") from None


def sniff(path: str | Path) -> str:
    """Returns the format a written dataset is in, from what is at that path.

    A path rather than a name, because the caller of a reader usually has a directory and not a recollection of which
    of the three layers last wrote it. The three signatures are distinct and none of them is a guess: an ``.h5`` file
    (or a directory holding exactly one), a directory holding a Zarr store (``zarr.json`` in v3, ``.zgroup`` in v2 -
    both are recognized, because the stores written before the format moved are still read), and a directory with
    ``meta/info.json``.

    Args:
        path: The dataset's path.

    Returns:
        One of :data:`READERS`.

    Raises:
        ExportError: If the path is not a dataset in any of the registered formats, naming what was looked for.
    """
    target = Path(path)
    if target.is_file() and target.suffix == ".h5":
        return "hdf5"
    if target.is_dir():
        if (target / "zarr.json").exists() or (target / ".zgroup").exists():
            return "zarr"
        if (target / "meta" / "info.json").exists():
            return "lerobot"
        if len(list(target.glob("*.h5"))) == 1:
            return "hdf5"
    raise ExportError(
        "format",
        f"{target} is not a dataset in any registered format; hdf5 is a .h5 file (or a directory holding one), "
        f"zarr is a directory holding zarr.json (v3) or .zgroup (v2), and lerobot is a directory with meta/info.json",
    )


def read_dataset(path: str | Path, file_format: str | None = None) -> Dataset:
    """Reads a written dataset back into the container the writers take.

    Args:
        path: The dataset's path - the file for a single-file format, the directory otherwise.
        file_format: One of :data:`READERS`, or ``None`` to recognize it from the path (:func:`sniff`).

    Returns:
        The dataset.

    Raises:
        ExportError: If the format is unknown, the path is not a dataset, or its library is missing.
    """
    name = sniff(path) if file_format is None else file_format
    return reader_for(name).read(Path(path))


def read_manifest(path: str | Path, file_format: str | None = None) -> dict[str, Any]:
    """Reads only a dataset's manifest, without its arrays.

    What a tool wants before it decides whether to read the arrays at all: the space, the representation, the channel
    names and the dimensions are all in here, and none of them needs the data.

    Args:
        path: The dataset's path.
        file_format: One of :data:`READERS`, or ``None`` to recognize it from the path.

    Returns:
        The manifest the writer stored.
    """
    name = sniff(path) if file_format is None else file_format
    return reader_for(name).manifest(Path(path))

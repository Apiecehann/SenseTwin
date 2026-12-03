"""The export half of a run: which datasets it writes and what the recording is projected into.

``--export`` and ``--export-config`` state the same fields two ways, and a field both state is refused rather than
ordered (:mod:`export.config`); this file holds that resolution and the write it ends in — one directory per (space,
representation, format) combination, read out of the recording **once**. It sits beside the tool because the tool's
``main`` is a sequence of stages and this is the one that turns a finished recording into training data.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from sensetwin.config.settings import ConfigFileError
from sensetwin.learning.export import WRITERS, write_dataset
from sensetwin.learning.export.config import DEFAULT_EXPORT, ExportConfigFile, read_export_config
from sensetwin.learning.export.readers.recording import dataset_of
from sensetwin.runs import RunDir
from sensetwin.learning.recording import RunRecorder, read_recording


def export_settings(args: argparse.Namespace) -> "ExportConfigFile | None":
    """Reads ``--export-config`` and folds the export flags into the one statement they are.

    The config is a file stating the export half of a run (:mod:`export.config`) and the flags are the same fields one
    at a time. **A field both state is refused** — ``ExportConfigFile.resolve`` is the rule, shared with
    ``tools/convert_run.py`` — and a field only one of them states is that one's. The flags are written back onto
    ``args`` as the *resolved* settings, so everything below reads one place and cannot disagree with this function
    about what was asked for.

    A flag's own default is ``None`` rather than a value, which is what makes "not stated" distinguishable from "stated
    as the default": ``--export-space joint`` beside a file that sets ``spaces`` is exactly the conflict this refuses.

    **A format is what decides whether a dataset is written at all**, and it is read from the *statements* rather than
    from the resolved block: a file that says nothing about formats, beside no ``--export``, is a run that writes its
    recording and no dataset — the tool's default format must not be filled in behind a caller who asked for nothing.
    A file that *states* ``formats`` is asking for datasets, so it exports.

    Args:
        args: The parsed command line. ``args.export``, ``args.export_space``, ``args.export_representation`` and
            ``args.export_chunk`` are rewritten in place with the resolved settings.

    Returns:
        The read file, or ``None`` when ``--export-config`` was not given.

    Raises:
        ConfigFileError: If the file cannot be read, a field it states was also given as a flag, or a flag names
            something the export does not carry.
    """
    file = None
    if args.export_config is not None:
        file = read_export_config(args.export_config)

    def listed(value: object) -> list | None:
        """Returns a repeated flag as a list, or ``None`` when it was not given at all."""
        return None if value is None else list(value)

    stated_formats = listed(args.export)

    def flags_of() -> dict[str, object]:
        """Returns the fields this command line states, a field left off as ``None``."""
        return {
            "formats": stated_formats,
            "spaces": listed(args.export_space),
            "representations": listed(args.export_representation),
            "chunk_size": args.export_chunk,
        }

    if stated_formats is not None:
        # A `--export` flag: this run writes datasets, and every field is resolved from the flag or the file.
        resolved = (
            file.resolve(**flags_of())
            if file is not None
            else replace(DEFAULT_EXPORT, **{name: value for name, value in flags_of().items() if value is not None})
        )
        args.export = [str(name) for name in resolved.formats]
        args.export_space = [str(name) for name in resolved.spaces]
        args.export_representation = [str(name) for name in resolved.representations]
        args.export_chunk = int(resolved.chunk_size)
        return file
    # No format was named. A file that states none either, beside no flag, is a run that writes its recording and no
    # dataset: nothing is filled in behind the caller, and the flags below stay exactly the way they were passed. The
    # *other* fields are still checked against the file and the exporter here, so a name neither carries is refused
    # rather than discovered later — but for nothing, because this run's other statements are not about a dataset.
    stated_formats = None if file is None or "formats" not in file.stated else list(file.block.formats)
    if stated_formats is None:
        if file is not None:
            file.resolve(**flags_of())
        return file
    # The file is what asks for the dataset: the flags it names are settled with it and the rest keep its own values.
    resolved = file.resolve(**flags_of())
    args.export = [str(name) for name in resolved.formats]
    args.export_space = [str(name) for name in resolved.spaces]
    args.export_representation = [str(name) for name in resolved.representations]
    args.export_chunk = int(resolved.chunk_size)
    return file


def export_datasets(
    recording: Path,
    *,
    spaces: list,
    representations: list,
    formats: list,
    chunk_size: int,
    root: Path,
    source: dict,
    successful_only: bool = False,
    limit: int | None = None,
) -> dict:
    """Writes one dataset per (space, representation, format) combination, out of a recording.

    Every combination is a separate directory rather than a mode on one dataset: the three layers are independent, so
    the artefact of choosing all three is a directory tree that says which choices produced it. The recording is read
    **once** and every combination is a reading of it - the file is the archive, and this is the projection
    (`export.readers.recording`).

    Args:
        recording: The recording to convert, or the run directory holding it.
        spaces: Coordinate spaces to export.
        representations: Action representations to export.
        formats: File formats to export.
        chunk_size: Chunk length for the relative representation [control steps].
        root: Directory to write the tree under.
        source: Provenance to add to the recording's own identity.
        successful_only: Whether to build the dataset out of only the episodes whose task predicate latched.
        limit: Keep at most this many of the selected episodes, in the order they closed.

    Returns:
        A JSON-able index: one entry per written dataset, with its path and its measured round-trip residual.
    """
    # Read the archive once and project each combination from that snapshot.
    # Formats without video support drop the same decoded frames at write
    # time rather than decoding the archive again per format.
    read = read_recording(recording)
    wants_videos = (
        any(WRITERS[name].carries_videos for name in formats)
        and bool(read.views)
    )
    combinations = [
        _export_combination(
            read,
            space,
            representation,
            formats=formats,
            chunk_size=chunk_size,
            root=root,
            source=source,
            successful_only=successful_only,
            limit=limit,
            wants_videos=wants_videos,
        )
        for space in spaces
        for representation in representations
    ]
    entries = [entry for group in combinations for entry in group]
    return {"datasets": entries}


def _export_combination(
    read: Any,
    space: Any,
    representation: Any,
    *,
    formats: list,
    chunk_size: int,
    root: Path,
    source: dict,
    successful_only: bool,
    limit: int | None,
    wants_videos: bool,
) -> list[dict[str, Any]]:
    tag = f"{space}-{representation}"
    try:
        dataset = dataset_of(
            read,
            space,
            representation,
            chunk_size=chunk_size,
            source=source,
            videos=wants_videos,
            successful_only=successful_only,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[run] export {tag} refused: {exc}", file=sys.stderr)
        return [
            {
                "space": str(space),
                "representation": str(representation),
                "error": str(exc),
            }
        ]
    _report_selection(tag, dataset)
    return [
        _write_export(
            dataset,
            space,
            representation,
            file_format,
            root,
        )
        for file_format in formats
    ]


def _report_selection(tag: str, dataset: Any) -> None:
    selection = dict(dataset.source.get("selection", {}))
    if selection.get("kept") == selection.get("recorded"):
        return
    # A smaller dataset is the intended result of success-only and limit
    # selection. Report both counts so omitted episodes remain measurable.
    print(
        f"[run] export {tag}: kept {selection.get('kept')} of "
        f"{selection.get('recorded')} recorded episode(s) "
        f"(successful_only={selection.get('successful_only')}, "
        f"limit={selection.get('limit')})"
    )


def _write_export(
    dataset: Any,
    space: Any,
    representation: Any,
    file_format: str,
    root: Path,
) -> dict[str, Any]:
    writer = WRITERS[file_format]
    written = dataset if writer.carries_videos else dataset.without_videos()
    path = write_dataset(
        written,
        root / f"{space}-{representation}" / file_format,
        file_format,
    )
    return {
        "space": str(space),
        "representation": str(representation),
        "format": file_format,
        "path": str(path.relative_to(root.parent)),
        "episodes": dataset.num_episodes,
        "frames": dataset.num_frames,
        "state_dim": dataset.state_dim,
        "action_dim": dataset.action_dim,
        "fps": dataset.fps,
        "chunk_size": dataset.chunk_size,
        "selection": dict(dataset.source.get("selection", {})),
        "videos": list(written.videos),
        "channel_names": {
            "observation.state": list(dataset.state_layout.channel_names),
            "action": list(dataset.action_layout.channel_names),
        },
        "reconstruction": {
            key: float(value)
            for key, value in dataset.reconstruction.items()
        },
    }


def read_export_file(args: argparse.Namespace) -> ExportConfigFile | None | int:
    # The export half is resolved here with the other two files, and for the same reason: an export config that cannot
    # be read is a usage error, and it is one that must not cost a collection. The flags and the file become one
    # statement on `args` (`export_settings`), so every read below is of the resolved settings.
    try:
        export_file = export_settings(args)
    except ConfigFileError as exc:
        print(f"{exc}", file=sys.stderr)
        return 3
    if export_file is not None:
        print(f"[run] export config {export_file.path}: {', '.join(export_file.stated)}")
    return export_file


def write_datasets(
    run: RunDir, recording: RunRecorder, spaces: list, representations: list, args: argparse.Namespace
) -> None:
    export_root = run.path / "datasets"
    index = export_datasets(
        recording.path,
        spaces=spaces,
        representations=representations,
        formats=list(dict.fromkeys(args.export)),
        chunk_size=args.export_chunk,
        root=export_root,
        source={},
        successful_only=bool(args.export_successful_only),
        limit=args.export_limit,
    )
    run.write_json("datasets.json", index)
    for entry in index["datasets"]:
        if "error" in entry:
            print(f"[run] export {entry['space']}-{entry['representation']}: refused", file=sys.stderr)
        else:
            print(
                f"[run] export {entry['space']}-{entry['representation']}/{entry['format']}: "
                f"{entry['episodes']} ep, {entry['frames']} frames, state {entry['state_dim']} "
                f"action {entry['action_dim']} -> {entry['path']}"
            )

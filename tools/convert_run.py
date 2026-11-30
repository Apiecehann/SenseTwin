"""A recording into datasets, on its own: the run already does this, and this is how it is redone.

`tools/run_task.py --export` writes its datasets out of its own recording as it finishes (`export.readers.recording`),
so a collection produces both artefacts in one command. This tool is for everything after that: an old recording whose
datasets were never written, a different space or representation from the same file, one format instead of eighteen, or a
conversion on a machine that has no simulator and no GPU — the export layers are numpy, and now so is their input.

**The output is the same dataset the run would have written.** The provenance a dataset carries is the *recording's own
identity* — the run's `RunInfo`, plus the task spec hash and observation groups the run annotated the file with — so
converting by hand and converting during the run produce the same manifest, and a checkpoint trained on either records
the same gate. Nothing here adds a key of its own; what it did is printed and nothing else. That includes the
selection: `--successful-only` and `--limit` are the run's `--export-successful-only` and `--export-limit`, and a
dataset converted from a recording with them is the same subset the run would have written, recorded in the same
`selection` key.

Usage:
    python tools/convert_run.py runs/<task>/<run>                                  # hdf5, joint, absolute
    python tools/convert_run.py runs/<task>/<run> --export hdf5 --export lerobot --space joint --space ee
    python tools/convert_run.py runs/<task>/<run> --successful-only --limit 50     # the first fifty that solved it
    python tools/convert_run.py <run>/recording.rrd --representation relative --chunk 8 --out /tmp/datasets
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deps.settings import ConfigFileError  # noqa: E402
from export import WRITERS, ActionRepresentation, ActionSpace, write_dataset  # noqa: E402
from export.config import DEFAULT_EXPORT, ExportCfg, read_export_config  # noqa: E402
from export.readers.recording import dataset_of  # noqa: E402
from recording import RecordingError, read_recording, recording_path  # noqa: E402

SUBDIR = "datasets"
"""The directory a conversion writes into, under the recording's own directory by default.

The same name the run uses, so a re-conversion lands where the run's own datasets would be and the two can be compared
by path rather than by recollection.
"""


def _settings(args: argparse.Namespace) -> ExportCfg:
    """Returns the export this command line describes, a config file and the flags composed field by field.

    The same rule ``tools/run_task.py`` follows, and the same implementation: the file's own ``resolve`` where there is
    one, and the tool's defaults where there is not. A flag that was not given is ``None`` rather than a value, which is
    what makes "not stated" distinguishable from "stated as the default" — ``--space joint`` beside a file that sets
    ``spaces`` is a field with two homes and is refused by its name.

    Nothing about the observation surface is stated here or in the file: a recording already carries the groups and the
    camera views the run collected it with, so a dataset is that recording's projection and a conversion has no surface
    of its own to choose (``docs/10-export`` §6b).

    Args:
        args: The parsed command line.

    Returns:
        The resolved export config.

    Raises:
        ConfigFileError: If the file cannot be read, a field it states was also given as a flag, or a flag names
            something the export does not carry.
    """
    if args.export_config is not None:
        file = read_export_config(args.export_config)
        return file.resolve(
            formats=None if args.export is None else list(args.export),
            spaces=None if args.space is None else list(args.space),
            representations=None if args.representation is None else list(args.representation),
            chunk_size=args.chunk,
        )
    given = {
        "formats": None if args.export is None else list(args.export),
        "spaces": None if args.space is None else list(args.space),
        "representations": None if args.representation is None else list(args.representation),
        "chunk_size": args.chunk,
    }
    return replace(DEFAULT_EXPORT, **{name: value for name, value in given.items() if value is not None})


def convert(
    source: str | Path,
    *,
    spaces: list[ActionSpace],
    representations: list[ActionRepresentation],
    formats: list[str],
    chunk_size: int = 1,
    out: str | Path | None = None,
    successful_only: bool = False,
    limit: int | None = None,
) -> dict:
    """Writes one dataset per (space, representation, format) combination, out of a recording.

    Args:
        source: The ``.rrd`` to convert, or the run directory holding it.
        spaces: Coordinate spaces to write.
        representations: Action representations to write.
        formats: File formats to write.
        chunk_size: Chunk length for ``relative`` [control steps].
        out: Directory to write the tree under, or ``None`` for ``<recording's directory>/datasets``.
        successful_only: Whether to build the dataset out of only the episodes whose task predicate latched.
        limit: Keep at most this many of the selected episodes, in the order they closed.

    Returns:
        An index: one entry per written dataset, or per refused combination, with its measured residual.

    Raises:
        RecordingError: If there is no recording at the path.
    """
    path = recording_path(source)
    recording = read_recording(path)
    root = Path(out) if out is not None else path.parent / SUBDIR
    wants_videos = any(WRITERS[name].carries_videos for name in formats) and bool(recording.views)
    entries: list[dict] = []
    for space in spaces:
        for representation in representations:
            tag = f"{space}-{representation}"
            try:
                dataset = dataset_of(
                    recording,
                    space,
                    representation,
                    chunk_size=chunk_size,
                    videos=wants_videos,
                    successful_only=successful_only,
                    limit=limit,
                )
            except Exception as exc:  # noqa: BLE001 - one refused combination must not lose the others
                print(f"[convert] {tag} refused: {exc}", file=sys.stderr)
                entries.append({"space": str(space), "representation": str(representation), "error": str(exc)})
                continue
            for file_format in formats:
                written = write_dataset(
                    dataset if WRITERS[file_format].carries_videos else dataset.without_videos(),
                    root / tag / file_format,
                    file_format,
                )
                entries.append(
                    {
                        "space": str(space),
                        "representation": str(representation),
                        "format": file_format,
                        "path": str(written.relative_to(root.parent)),
                        "episodes": dataset.num_episodes,
                        "frames": dataset.num_frames,
                        "state_dim": dataset.state_dim,
                        "action_dim": dataset.action_dim,
                        "fps": dataset.fps,
                        "chunk_size": dataset.chunk_size,
                        "selection": dict(dataset.source.get("selection", {})),
                        "videos": list(
                            dataset.videos if WRITERS[file_format].carries_videos else dataset.without_videos().videos
                        ),
                        "reconstruction": {key: float(value) for key, value in dataset.reconstruction.items()},
                    }
                )
    return {
        "recording": path.name,
        "rows": recording.rows,
        "episodes": len(recording.events),
        "spaces": [str(space) for space in spaces],
        "representations": [str(representation) for representation in representations],
        "chunk_size": int(chunk_size),
        "datasets": entries,
    }


def main(argv: list[str] | None = None) -> int:
    """Converts a recording into datasets.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv``.

    Returns:
        ``0`` on success, ``3`` for a recording that cannot be read or converted.
    """
    parser = argparse.ArgumentParser(description="Convert a run's recording into training datasets (docs/11-recording).")
    parser.add_argument("recording", help="a recording.rrd, or the run directory holding it")
    parser.add_argument(
        "--export",
        action="append",
        default=None,
        choices=sorted(WRITERS),
        help="file format to write; repeat for more than one (default: hdf5, or whatever --export-config states)",
    )
    parser.add_argument(
        "--export-config",
        default=None,
        metavar="FILE",
        help="a file stating the export half of this conversion in one place: the formats, the spaces, the "
        "representations, the chunk and the observation groups (see export.config). A field it names may not also be "
        "given as a flag — one setting has one home — and a field it leaves out is the tool's default",
    )
    parser.add_argument(
        "--space",
        action="append",
        default=None,
        choices=[str(space) for space in ActionSpace],
        help=f"coordinate space; repeat for more than one (default: {ActionSpace.JOINT})",
    )
    parser.add_argument(
        "--representation",
        action="append",
        default=None,
        choices=[str(rep) for rep in ActionRepresentation],
        help=f"action representation; repeat for more than one (default: {ActionRepresentation.ABSOLUTE})",
    )
    parser.add_argument("--chunk", type=int, default=None, help="chunk length the relative representation anchors on")
    parser.add_argument(
        "--successful-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="build the dataset out of only the episodes whose task predicate latched",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="keep at most the first N of the selected episodes, in the order they closed",
    )
    parser.add_argument("--out", default=None, help=f"where to write the tree (default: <run>/{SUBDIR})")
    args = parser.parse_args(argv)

    try:
        settings = _settings(args)
    except ConfigFileError as exc:
        print(f"[convert] {exc}", file=sys.stderr)
        return 3

    try:
        index = convert(
            args.recording,
            spaces=[ActionSpace(name) for name in settings.spaces],
            representations=[ActionRepresentation(name) for name in settings.representations],
            formats=list(dict.fromkeys(settings.formats)),
            chunk_size=settings.chunk_size,
            out=args.out,
            successful_only=bool(args.successful_only),
            limit=args.limit,
        )
    except RecordingError as exc:
        print(f"[convert] {exc}", file=sys.stderr)
        return 3

    print(
        f"[convert] {index['recording']}: {index['rows']} row(s), {index['episodes']} episode(s) -> "
        f"{len([entry for entry in index['datasets'] if 'error' not in entry])} dataset(s)"
    )
    for entry in index["datasets"]:
        if "error" in entry:
            print(f"[convert] {entry['space']}-{entry['representation']}: refused", file=sys.stderr)
        else:
            selection = entry.get("selection", {})
            if selection.get("kept") != selection.get("recorded"):
                print(
                    f"[convert] {entry['space']}-{entry['representation']}: kept {selection.get('kept')} of "
                    f"{selection.get('recorded')} recorded episode(s) (successful_only="
                    f"{selection.get('successful_only')}, limit={selection.get('limit')})"
                )
            print(
                f"[convert] {entry['space']}-{entry['representation']}/{entry['format']}: {entry['episodes']} ep, "
                f"{entry['frames']} frames, state {entry['state_dim']} action {entry['action_dim']} -> {entry['path']}"
            )
    return 0 if any("error" not in entry for entry in index["datasets"]) else 3


if __name__ == "__main__":
    raise SystemExit(main())

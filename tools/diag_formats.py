"""Measure the three file formats on one real dataset: files, bytes and a round trip per format.

The file counts and the sizes in ``docs/10-export`` section 5 come from here, and they are the one property of the
export layer a unit test cannot state: how many filesystem objects a dataset becomes in each format. The round trip is
the same claim ``tests/export/test_readers.py`` pins at fixture scale, re-measured here on a recorded collection -
which is the check that the formats agree on *this* data rather than on a synthetic pair of episodes.

::

    python tools/diag_formats.py runs/<task>/<run>/datasets/joint-absolute/hdf5
    python tools/diag_formats.py <dataset> --out runs/format_measure

The source may be any dataset a reader recognizes; the output defaults to ``runs/format_measure`` and is written fresh
each time, because the numbers are only comparable between formats when all three are written from one reading.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export import WRITERS, read_dataset, write_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Writes one dataset in every registered format and reports each one's cost.

    Args:
        argv: Command line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: ``0`` when every format round-tripped identically, ``1`` otherwise.
    """
    parser = argparse.ArgumentParser(prog="python tools/diag_formats.py", description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="a dataset any reader recognizes: a directory, or an .h5 file")
    parser.add_argument("--out", default="runs/format_measure", help="where to write the three copies")
    args = parser.parse_args(argv)

    dataset = read_dataset(args.dataset)
    print(
        f"source {args.dataset}: {dataset.num_episodes} episodes, {dataset.num_frames} frames, "
        f"state {dataset.state_dim}, action {dataset.action_dim}, "
        f"{dataset.space}/{dataset.representation}"
    )
    identical = True
    for name in sorted(WRITERS):
        written = write_dataset(dataset, Path(args.out) / name, name)
        directory = written.parent if written.is_file() else written
        files = [path for path in directory.rglob("*") if path.is_file()]
        total = sum(path.stat().st_size for path in files)
        rebuilt = read_dataset(written, name)
        # Row by row, because the two container types hold numpy arrays and dataclass equality would refuse to compare
        # them at all. The manifest is compared whole, which is where the layouts and the reconstruction live.
        same = (
            rebuilt.to_dict() == dataset.to_dict()
            and len(rebuilt.rows) == len(dataset.rows)
            and all(
                (left.state == right.state).all() and (left.action == right.action).all()
                for left, right in zip(dataset.rows, rebuilt.rows, strict=True)
            )
        )
        identical = identical and same
        print(f"{name:8s} files={len(files):5d} bytes={total:10d} round_trip_identical={same}")
    return 0 if identical else 1


if __name__ == "__main__":
    raise SystemExit(main())

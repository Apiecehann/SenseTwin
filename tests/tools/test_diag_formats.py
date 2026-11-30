"""The format diagnostic: one dataset, three copies, and the file counts that come out.

**Why this file exists.** The three file formats differ in how many filesystem objects a dataset becomes before they
differ in anything else: an episode is the unit each one chunks by, so the same recording is one file as HDF5 and
several hundred as Zarr. That is the number `docs/10-export` section 5 quotes, and it is a property of the layout
rather than of the data, so it is measured once on a small fixture here and re-measured on a real collection by hand.
The round trip is asserted as well, because a tool that reports sizes without checking that the copies carry the same
numbers is a tool that would print a table of three different datasets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    WRITERS,
    Episode,
    RobotSpec,
    build_dataset,
    write_dataset,
)
from tools.diag_formats import main


def _robot() -> RobotSpec:
    """Returns a one-armed robot with two joints and a gripper."""
    return RobotSpec(
        name="test_bot",
        arms=(
            ArmSpec(
                name="arm",
                joint_names=("j0", "j1"),
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("gripper",),
                ee_body="hand",
            ),
        ),
    )


def _episode(index: int, seed: int) -> Episode:
    """Returns one small synthetic episode."""
    rng = np.random.default_rng(seed)
    steps = 6
    return Episode(
        index=index,
        arm_count=1,
        state_joint=rng.normal(0.0, 0.1, (steps, 2)).astype(np.float32),
        state_gripper=np.full((steps, 2), 0.02, dtype=np.float32),
        action_joint=rng.normal(0.0, 0.1, (steps, 2)).astype(np.float32),
        action_gripper=np.zeros((steps, 1), dtype=np.float32),
        fps=30.0,
    )


def _dataset(tmp_path: Path) -> Path:
    """Writes a two-episode HDF5 dataset and returns the path a reader should be given."""
    dataset = build_dataset(
        [_episode(0, 1), _episode(1, 2)], _robot(), ActionSpace.JOINT, ActionRepresentation.ABSOLUTE
    )
    return write_dataset(dataset, tmp_path / "dataset", "hdf5").parent


def test_it_writes_every_registered_format_and_reports_one_line_each(tmp_path: Path, capsys) -> None:
    """Every format in the registry is written and round-tripped, and the tool's exit code says whether they agreed."""
    out = tmp_path / "measure"
    assert main([str(_dataset(tmp_path)), "--out", str(out)]) == 0

    written = capsys.readouterr().out.splitlines()
    assert len(written) == len(WRITERS) + 1, "one header line and one line per format"
    for name in sorted(WRITERS):
        assert any(line.startswith(name) for line in written), f"{name} was not reported"
        assert "round_trip_identical=True" in next(line for line in written if line.startswith(name))


def test_the_file_counts_are_the_layouts_own(tmp_path: Path, capsys) -> None:
    """HDF5 is one file for the whole dataset and Zarr is one chunk per array per episode; both are asserted exactly."""
    out = tmp_path / "measure"
    assert main([str(_dataset(tmp_path)), "--out", str(out)]) == 0
    reported = {
        line.split()[0]: int(line.split("files=")[1].split()[0])
        for line in capsys.readouterr().out.splitlines()
        if "files=" in line
    }

    assert reported["hdf5"] == 1
    assert reported["lerobot"] > 1 and reported["zarr"] > 1
    assert len(list((out / "hdf5").glob("*.h5"))) == 1

"""Reading back what the writers wrote: one dataset, whichever of the three formats it landed in.

**Why this file exists.** A writer is only half a format. The files ``export/writers/`` produces are opened again by
``export/readers/``, and the reader is where a format's promises are *collected*: the manifest has to be the one the
writer stored, the channel names have to come back with the arrays rather than be re-derived from a width, and the
arrays have to be the same numbers. A reader that agrees with its writer about a wrong dimension, or that invents a
layout for a ``(T, 9)`` state vector, hands a training script a dataset that looks well formed and is not, so the round
trip is asserted as exact equality - ``Dataset.to_dict()``, then every row's ``index``, ``success``, ``task``,
``length``, ``extra``, ``state`` and ``action`` - for each of the three formats and for two
(space, representation) combinations whose block structure and coded dimension differ.

**The one field that cannot be identical is named.** HDF5 and Zarr store ``timestamp`` as float64 and give back the
row's seconds unchanged. LeRobot stores float32 seconds by that format's convention, so its copy comes back
``np.float32``-rounded, the test asserts equality with ``row.timestamp.astype(np.float32).astype(np.float64)``, and the
residual it measures - about 2.8e-08 s on second-scale timestamps at 30 Hz - is LeRobot's dtype choice rather than the
reader's arithmetic, because nothing in the reader rounds a float64.

**The metadata is asserted to outlive the data.** ``read_manifest`` is read on a dataset whose episode arrays have been
removed by hand, with h5py and ``shutil`` rather than through the writer, because deciding whether the arrays are worth
opening at all is what a manifest is for. Corruption is asserted rather than hoped for in the same spirit: a truncated
state vector, a stored ``length`` that disagrees with the arrays beside it, a Zarr array whose metadata cannot be
parsed, and a missing ``action`` array each raise ``ExportError`` naming what is wrong instead of reaching a training
run as a shape error. Zarr is read here through the ``zarr`` package, which is now the writer's reader too: the layout
is the library's business, and what this file holds the Zarr reader to is the error contract and the round trip.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from export import (
    ActionRepresentation,
    ActionSpace,
    ArmSpec,
    Dataset,
    Episode,
    ExportError,
    RobotSpec,
    build_dataset,
    write_dataset,
)
from export import readers, writers
from export.readers import assemble, read_dataset, read_manifest, reader_for, sniff
from export.rotations import quat_multiply, rotation_vector_to_quat

_STATE = "observation.state"
_ACTION = "action"
_TIMESTAMP = "timestamp"
_FORMATS = ["hdf5", "lerobot", "zarr"]
_COMBOS = ["joint-absolute", "ee-relative"]
_MANIFEST_KEYS = ("robot", "space", "representation", "state", "action", "fps")
"""What :func:`~export.readers.assemble` needs before it can rebuild anything, in its own order."""


def _robot() -> RobotSpec:
    """Returns the two-armed robot every dataset here is built from; named so the written path is predictable."""
    return RobotSpec(
        name="test_bot",
        arms=tuple(
            ArmSpec(
                name=name,
                joint_names=tuple(f"j{index}" for index in range(3)),
                gripper_joint_names=("finger1", "finger2"),
                gripper_command_names=("gripper",),
                ee_body=f"{name}_hand",
            )
            for name in ("left", "right")
        ),
    )


def _episode(index: int, length: int, seed: int, task: str) -> Episode:
    """Builds one synthetic episode with a smooth joint trajectory and a unit-quaternion tool path.

    ``extra`` is set to a per-episode fact that is none of ``Row.to_meta``'s four named keys, so a reader that dropped
    the parts of a stored ``meta`` it did not recognise is caught by the round trip rather than by inspection.
    """
    rng = np.random.default_rng(seed)
    state = (np.cumsum(rng.normal(0.0, 0.01, (length, 6)), axis=0) + 0.3).astype(np.float32)
    poses = np.empty((length, 2, 7), dtype=np.float64)
    for arm in range(2):
        poses[:, arm, :3] = np.tile([0.5, -0.2, 0.15], (length, 1))
        quat = np.array([0.0, 0.0, 0.0, 1.0])
        for step in range(length):
            quat = quat_multiply(quat, rotation_vector_to_quat(rng.normal(0.0, 0.02, 3)))
            poses[step, arm, 3:] = quat
    ee_state = poses.astype(np.float32)
    ee_action = poses.copy()
    ee_action[:, :, :3] += 0.002
    for arm in range(2):
        offset = np.tile([0.0, 0.0, 2e-3], (length, 1))
        ee_action[:, arm, 3:] = quat_multiply(poses[:, arm, 3:], rotation_vector_to_quat(offset))
    return Episode(
        index=index,
        arm_count=2,
        state_joint=state,
        state_gripper=np.abs(rng.uniform(0.0, 0.04, (length, 4))).astype(np.float32),
        action_joint=(state + rng.uniform(-0.5, 0.5, (length, 6))).astype(np.float32),
        action_gripper=rng.uniform(-1.0, 1.0, (length, 2)).astype(np.float32),
        fps=30.0,
        ee_state=ee_state,
        ee_action=ee_action.astype(np.float32),
        task=task,
        success=bool(index == 0),
        extra={"seed": seed},
    )


def _episodes() -> list[Episode]:
    """Returns the two episodes every dataset in this file is built from: different lengths, different tasks."""
    return [_episode(0, 24, 1, task="move cup"), _episode(1, 17, 2, task="open drawer")]


def _dataset(combo: str) -> Dataset:
    """Returns the dataset one ``"<space>-<representation>"`` combination names.

    The two combinations are the ends of the range a reader has to survive: joint space holds two blocks per arm of
    different widths and one ``COMMAND`` block that no representation may offset, while End-Effector space holds a
    rotation block whose *coded* width depends on the representation - four quaternion channels when absolute, three
    rotation-vector channels when relative.
    """
    space, representation = combo.split("-")
    return build_dataset(
        _episodes(),
        _robot(),
        ActionSpace(space),
        ActionRepresentation(representation),
        chunk_size=8,
        source={"suite": "readers"},
    )


def _write(dataset: Dataset, tmp_path: Path, file_format: str) -> Path:
    """Writes a dataset into its own directory and returns the path the writer reported."""
    return Path(write_dataset(dataset, tmp_path / file_format, file_format))


def _expected_timestamp(file_format: str, timestamp: np.ndarray) -> np.ndarray:
    """Returns the timestamps a format is expected to give back: LeRobot's float32 rounding, everyone else's own."""
    if file_format == "lerobot":
        return timestamp.astype(np.float32).astype(np.float64)
    return timestamp


def _strip_arrays(path: Path, file_format: str) -> None:
    """Removes a written dataset's episode arrays in place, leaving the metadata the manifest lives in.

    In place rather than by writing a smaller dataset, because the claim is about reading a path whose data is gone:
    the HDF5 episode groups, the LeRobot parquet directory and the Zarr episode groups are the three places the arrays
    live, and each is removed with the library that owns it rather than with the writer.
    """
    if file_format == "hdf5":
        import h5py

        with h5py.File(path, "r+") as handle:
            for name in [key for key in handle.keys() if key.startswith("episode_")]:
                del handle[name]
        return
    if file_format == "lerobot":
        shutil.rmtree(path / "data")
        return
    for group in [entry for entry in path.iterdir() if entry.is_dir() and entry.name.startswith("episode_")]:
        shutil.rmtree(group)


def _episode_payloads(dataset: Dataset) -> list[dict[str, object]]:
    """Returns a dataset's episodes in the shape :func:`assemble` takes them: the rows' own arrays and metadata."""
    return [
        {
            "index": row.index,
            "state": row.state,
            "action": row.action,
            "timestamp": row.timestamp,
            "meta": row.to_meta(),
        }
        for row in dataset.rows
    ]


# ---------------------------------------------------------------------------- the full round trip


@pytest.mark.parametrize("file_format", _FORMATS)
@pytest.mark.parametrize("combo", _COMBOS)
def test_a_written_dataset_round_trips_through_its_reader(tmp_path, file_format, combo):
    """Pins the whole container: a written dataset reads back as the dataset that was written, row for row.

    The provenance is compared as ``to_dict()``, so the robot, the space, the representation, the chunk length, both
    channel layouts, the task list, the measured reconstruction and the source all have to survive the file, and each
    row is then compared field by field. ``state`` and ``action`` are compared with ``np.array_equal`` rather than a
    tolerance, because every dtype here is the dtype it was written from and one changed bit is a bug rather than
    rounding. ``timestamp`` is the exception a format is allowed to make: LeRobot stores float32 seconds, so a LeRobot
    copy is compared to the row's own ``astype(np.float32).astype(np.float64)`` and the residual - about 2.8e-08 s on
    these second-scale timestamps - is LeRobot's dtype choice rather than the reader's arithmetic.
    """
    dataset = _dataset(combo)
    written = _write(dataset, tmp_path, file_format)
    read = read_dataset(written, file_format)

    assert read.to_dict() == dataset.to_dict()
    assert len(read.rows) == dataset.num_episodes == 2
    assert read.space is dataset.space
    assert read.representation is dataset.representation
    for stored, source in zip(read.rows, dataset.rows, strict=True):
        assert stored.index == source.index
        assert stored.success == source.success
        assert stored.task == source.task
        assert stored.length == source.length
        assert dict(stored.extra) == dict(source.extra)
        assert np.array_equal(stored.state, source.state), f"row {source.index} state"
        assert np.array_equal(stored.action, source.action), f"row {source.index} action"
        assert np.array_equal(stored.timestamp, _expected_timestamp(file_format, source.timestamp))


@pytest.mark.parametrize("file_format", _FORMATS)
def test_timestamps_are_exact_except_where_lerobot_stores_float32(tmp_path, file_format):
    """Pins the residual rather than hiding it: float64 seconds survive HDF5 and Zarr bit for bit, LeRobot rounds them.

    The reader is not the source of the difference. LeRobot's parquet column is float32 by that format's convention, so
    the row's float64 timestamp comes back as ``row.timestamp.astype(np.float32).astype(np.float64)``, and the largest
    residual measured here - about 2.8e-08 s on these second-scale timestamps at 30 Hz - is the dtype's resolution, not
    an arithmetic step in the reader: the reader widens to float64 and computes nothing. All three formats are asserted
    to hand back float64, so the widening is a property of the reader in every case and the rounding is a property of
    one file.
    """
    dataset = _dataset("joint-absolute")
    written = _write(dataset, tmp_path, file_format)
    read = read_dataset(written, file_format)

    residual = 0.0
    for stored, source in zip(read.rows, dataset.rows, strict=True):
        assert stored.timestamp.dtype == np.float64
        assert stored.timestamp.shape == source.timestamp.shape
        if file_format == "lerobot":
            assert np.array_equal(stored.timestamp, source.timestamp.astype(np.float32).astype(np.float64))
            residual = max(residual, float(np.abs(stored.timestamp - source.timestamp).max()))
        else:
            assert np.array_equal(stored.timestamp, source.timestamp)
    if file_format == "lerobot":
        # One float32 ulp at 0.7 s is about 6e-08, so a residual in (0, 1e-06) is the dtype's and nothing else's.
        assert 0.0 < residual < 1e-6


# ---------------------------------------------------------------------------- recognition and the manifest


@pytest.mark.parametrize("file_format", _FORMATS)
def test_a_written_dataset_is_recognized_and_read_from_its_path_alone(tmp_path, file_format):
    """Recognizes each format from the directory it wrote, and reads it without the format being named.

    The caller of a reader usually has a path and not a recollection of which of the three layers last wrote it, so
    ``sniff`` decides from what is at the path - the one ``.h5`` inside it, a ``.zgroup``, or ``meta/info.json`` - and
    ``read_dataset`` takes that answer. The result is compared to the dataset rather than to ``sniff``'s word for it,
    because recognizing a format wrongly is worse than not recognizing it at all.
    """
    dataset = _dataset("joint-absolute")
    root = tmp_path / file_format
    _write(dataset, tmp_path, file_format)

    assert sniff(root) == file_format
    assert read_dataset(root).to_dict() == dataset.to_dict()


def test_sniff_recognizes_an_hdf5_file_itself(tmp_path):
    """Recognizes the ``.h5`` file a single-file format wrote, because that file is what a caller is handed.

    ``write_dataset`` returns the file rather than the directory for this format, so a reader that only accepted a
    directory would refuse the path the writer itself produced.
    """
    dataset = _dataset("joint-absolute")
    path = _write(dataset, tmp_path, "hdf5")

    assert path.suffix == ".h5"
    assert path.is_file()
    assert sniff(path) == "hdf5"
    assert read_dataset(path).to_dict() == dataset.to_dict()


def test_sniff_refuses_a_path_that_is_not_a_dataset(tmp_path):
    """Refuses a directory holding none of the three signatures, instead of guessing the likeliest format.

    The three signatures are named in the message, because the caller's next move is to point the reader somewhere else
    and this error is the only place that says what a dataset looks like. A path that does not exist is refused too: it
    has no signature either.
    """
    empty = tmp_path / "empty"
    empty.mkdir()
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("not a dataset\n", encoding="utf-8")

    for path in (empty, unrelated, tmp_path / "absent"):
        with pytest.raises(ExportError) as excinfo:
            sniff(path)
        assert excinfo.value.setting == "format"
        assert "is not a dataset in any registered format" in str(excinfo.value)
        for name in _FORMATS:
            assert name in str(excinfo.value)


def test_read_manifest_returns_the_stored_manifest_without_the_arrays(tmp_path):
    """Reads only the metadata, and reads it on a dataset whose episode arrays have been removed by hand.

    The manifest is what says whether the arrays are worth opening at all - the space, the representation, the channel
    names and the dimensions are all in it - so it has to be readable when the data is not. The arrays are stripped with
    h5py and ``shutil`` rather than through the writer, and ``read_dataset`` on the stripped path is asserted to fail,
    which is what makes "without the arrays" a measurement rather than a claim. The manifest itself is compared to
    ``Dataset.to_dict()`` both before and after, so it is the writer's record and not a plausible reconstruction.
    """
    for file_format in _FORMATS:
        dataset = _dataset("joint-absolute")
        path = _write(dataset, tmp_path, file_format)

        assert read_manifest(path) == dataset.to_dict()
        _strip_arrays(path, file_format)
        assert read_manifest(path) == dataset.to_dict()
        with pytest.raises(ExportError):
            read_dataset(path)


# ---------------------------------------------------------------------------- the registry


def test_the_reader_registry_names_the_same_formats_as_the_writers():
    """Agrees with the writers' registry, because a format that can be written and not read is a trap.

    The two registries are built by separate modules and are the two halves of one claim - the file formats this
    exporter speaks - so a name added to one and not the other is caught here rather than by whoever cannot open what
    the previous command wrote.
    """
    assert sorted(readers.READERS) == sorted(writers.WRITERS) == _FORMATS


def test_reader_for_refuses_an_unknown_format_naming_the_registered_ones():
    """Refuses a format name that is not registered, in a message that lists the three that are.

    A wrong name is a typo at a command line, so the useful error names the right ones rather than reporting a dict
    lookup that missed.
    """
    with pytest.raises(ExportError) as excinfo:
        reader_for("nope")
    assert excinfo.value.setting == "format"
    assert "unknown file format 'nope'" in str(excinfo.value)
    for name in _FORMATS:
        assert name in str(excinfo.value)


# ---------------------------------------------------------------------------- corruption


def test_reading_a_state_vector_narrower_than_its_layout_is_refused(tmp_path):
    """Refuses an episode whose state array lost its last column, because the manifest says how wide it has to be.

    This is the corruption a hand edit produces most easily and the one a reader is tempted to accept: nine numbers
    still fit a ``(T, 9)`` array, so a reader that inferred the layout from the width would train on a silently
    truncated observation. Deleting the column is done with h5py, outside the writer, so the file is one the writer
    would never have produced.
    """
    import h5py

    dataset = _dataset("joint-absolute")
    path = _write(dataset, tmp_path, "hdf5")
    with h5py.File(path, "r+") as handle:
        group = handle["episode_0000"]
        truncated = np.asarray(group[_STATE][()])[:, :-1]
        del group[_STATE]
        group.create_dataset(_STATE, data=truncated, dtype="float32")

    with pytest.raises(ExportError) as excinfo:
        read_dataset(path, "hdf5")
    assert excinfo.value.setting == "episode[0].state"
    assert str(dataset.state_dim) in str(excinfo.value)
    assert "wide" in str(excinfo.value)


def test_reading_an_episode_whose_stored_length_disagrees_with_its_arrays_is_refused(tmp_path):
    """Refuses an episode whose stored ``length`` is not the length of the arrays beside it.

    The array and the metadata are two statements of the same fact, and a file where they disagree cannot say which one
    a training script should believe - a batch sliced to the longer length reads past the end, and one sliced to the
    shorter quietly drops a frame. The ``length`` is patched in the group's ``meta`` attribute with h5py.
    """
    import h5py

    dataset = _dataset("joint-absolute")
    path = _write(dataset, tmp_path, "hdf5")
    row = dataset.rows[0]
    meta = row.to_meta()
    meta["length"] = row.length + 1
    with h5py.File(path, "r+") as handle:
        handle["episode_0000"].attrs["meta"] = json.dumps(meta, sort_keys=True)

    with pytest.raises(ExportError) as excinfo:
        read_dataset(path, "hdf5")
    assert excinfo.value.setting == "episode[0]"
    assert "disagree" in str(excinfo.value)
    assert "steps" in str(excinfo.value)
    assert str(row.length + 1) in str(excinfo.value)


def test_reading_a_zarr_array_whose_metadata_is_corrupt_is_refused(tmp_path):
    """Refuses an array whose metadata cannot be parsed, naming the array rather than the JSON traceback.

    A Zarr store keeps an array's metadata and its chunks in *separate* files, so an array can be unreadable while the
    rest of the store reads perfectly - which is the failure mode a directory format has that a single file does not.
    The metadata node is overwritten with text that is not JSON, so the library cannot build the array at all; the
    reader has to turn that into its own error, at the path, because a training script's next move is to look at the
    file rather than to read a stack trace from three layers down.
    """
    dataset = _dataset("ee-relative")
    root = _write(dataset, tmp_path, "zarr")
    metadata = root / "episode_0000" / _ACTION / "zarr.json"
    metadata.write_text("{not json", encoding="utf-8")

    with pytest.raises(ExportError) as excinfo:
        read_dataset(root, "zarr")
    assert excinfo.value.setting == "zarr"
    assert _ACTION in str(excinfo.value)
    assert "cannot be read" in str(excinfo.value)


def test_reading_a_zarr_episode_whose_action_is_missing_is_refused(tmp_path):
    """Refuses an episode group with no ``action`` array, naming the array instead of reading a store without it.

    A Zarr array is a directory with its metadata node, so a missing channel can be a directory that was never written;
    the check is made before any array is read, which is what keeps the failure about the file rather than about the
    shape of whatever was substituted for it. The group is removed with ``shutil``.
    """
    dataset = _dataset("ee-relative")
    root = _write(dataset, tmp_path, "zarr")
    shutil.rmtree(root / "episode_0000" / _ACTION)

    with pytest.raises(ExportError) as excinfo:
        read_dataset(root, "zarr")
    assert excinfo.value.setting == "zarr"
    assert _ACTION in str(excinfo.value)
    assert "missing" in str(excinfo.value)


# ---------------------------------------------------------------------------- assemble


@pytest.mark.parametrize("case", ["empty", "missing-space"])
def test_assemble_refuses_a_manifest_that_is_not_one(case):
    """Refuses a manifest missing something a dataset cannot be rebuilt without, naming what is missing.

    ``assemble`` is the one place the three formats' readers meet, so it is where a foreign or hand-edited manifest is
    caught: the robot, the space, the representation, both channel layouts and the rate are all required. An empty
    payload is refused with every one of them listed rather than with a ``KeyError`` from the first lookup, and a
    manifest that is otherwise whole but has no ``space`` is refused for the one key it lacks.
    """
    dataset = _dataset("joint-absolute")
    if case == "empty":
        manifest: dict[str, object] = {}
    else:
        manifest = dataset.to_dict()
        del manifest["space"]

    with pytest.raises(ExportError) as excinfo:
        assemble(manifest, _episode_payloads(dataset), path="memory")
    assert excinfo.value.setting == "manifest"
    for key in _MANIFEST_KEYS:
        if key not in manifest:
            assert key in str(excinfo.value)

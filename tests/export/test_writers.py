"""The third export layer: the same dataset written as HDF5, LeRobot v2.0 and Zarr, read back by other readers.

**Why this file exists.** A writer is the one layer whose mistakes leave the process: a transposed block, a channel
offset that only an arm-major layout exposes, or a metadata field that disagrees with the array beside it all produce
a file that opens cleanly and trains on the wrong numbers. So every format is checked from the *outside* - the HDF5
file with ``h5py``, the LeRobot chunk with ``pyarrow``, the Zarr store with the ``zarr`` package that defines the
format. The arrays are compared to the dataset's own rows and the assertion is exact equality, not a tolerance: every
one of these dtypes is the dtype it was written from, so a difference of one bit is a bug rather than rounding.

**Zarr's layout is no longer checked here, because it is no longer written here.** The writer hands the format to the
package that owns it, so the questions left for this file are the ones the writer still decides: that the store is the
package's v3 default (no format argument is passed), that each array is one uncompressed chunk on disk, and that the
metadata sits on the attributes the reader looks at. How a reader agrees with it is then a question about the
*library*, and the check that carries weight is the v2 store written before this change, which has to keep reading.

**Two format decisions are measured and stated rather than assumed.** LeRobot stores ``timestamp`` as float32, which
is LeRobot's own dtype, so a float64 row timestamp survives only to 2.782e-08 s (measured over the two datasets
below, 41 frames at 30 Hz); the test asserts equality with the float32 rounding of the row and names the difference in
its docstring. Zarr stores float64 there and is exact. The manifest every format carries is the dataset's own
``to_dict()``, and all three are read back and compared to it, because a format that stores *almost* the same
provenance is one that cannot be reconstructed from any of them.
"""

from __future__ import annotations

import json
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
    WRITERS,
    build_dataset,
    read_dataset,
    write_dataset,
    writer_for,
)
from export.rotations import quat_multiply, rotation_vector_to_quat
from export.writers import hdf5, lerobot

_STATE = "observation.state"
_ACTION = "action"
_TIMESTAMP = "timestamp"
_FORMATS = ["hdf5", "lerobot", "zarr"]
_KINDS = ["joint-relative", "ee-absolute"]


def _robot() -> RobotSpec:
    """Returns the two-armed robot the written datasets come from; named so the written path is predictable."""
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
    """Builds one synthetic episode with a smooth joint trajectory and a unit-quaternion tool path."""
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
    )


def _dataset(kind: str) -> Dataset:
    """Returns one of the two datasets every format is round-tripped with.

    They are the two ends of the range the writers have to survive: joint space has two blocks per arm of different
    widths in the same vector, and End-Effector space has a four-channel rotation block whose columns are a
    quaternion, so a writer that transposed or reordered anything would be caught by either one of them.
    """
    episodes = [
        _episode(0, 24, 1, task="move cup"),
        _episode(1, 17, 2, task="open drawer"),
    ]
    if kind == "joint-relative":
        return build_dataset(episodes, _robot(), ActionSpace.JOINT, ActionRepresentation.RELATIVE, chunk_size=8)
    return build_dataset(episodes, _robot(), ActionSpace.EE, ActionRepresentation.ABSOLUTE, chunk_size=8)


def _zarr_package():
    """Imports ``zarr``, the package the writer imports inside its own call.

    Named so that the tests below read as "the library that defines the format", and so that the writer module
    ``export.writers.zarr`` imported at the top of this file is never confused with the package of the same name.
    """
    import zarr

    return zarr


def _chunks(directory: Path) -> list[Path]:
    """Returns the chunk files under one array's directory: the data, with the metadata nodes left out.

    A Zarr v3 node's metadata is the ``zarr.json`` beside its chunks, so "everything that is not ``zarr.json``" is the
    data - which is what makes the two claims below measurable from the filesystem rather than from the library's
    description of itself.
    """
    return sorted(path for path in directory.rglob("*") if path.is_file() and path.name != "zarr.json")


def _assert_exact(stored: np.ndarray, source: np.ndarray) -> None:
    """Asserts a stored array is the source array bit for bit, with shape and dtype."""
    assert stored.shape == source.shape
    assert stored.dtype == source.dtype
    assert float(np.abs(stored.astype(np.float64) - source.astype(np.float64)).max()) == 0.0


# ---------------------------------------------------------------------------- HDF5


@pytest.mark.parametrize("kind", _KINDS)
def test_hdf5_stores_every_row_exactly_and_a_second_reader_agrees(tmp_path, kind):
    """One group per episode and one dataset per channel, read back twice: once with the module's helper and once
    through ``h5py`` directly.

    The second read is the one that matters - the helper and the writer could share a misunderstanding of the group
    naming - and both are held to exact equality with the dataset's rows, because HDF5 round-trips float32 and float64
    without touching a bit.
    """
    dataset = _dataset(kind)
    path = write_dataset(dataset, tmp_path, "hdf5")
    assert path == tmp_path / f"{dataset.robot.name}.h5"
    assert path.is_file()

    manifest, payload = hdf5.read_episode(path, 0)
    assert manifest == dataset.to_dict()
    for row in dataset.rows:
        _, payload = hdf5.read_episode(path, row.index)
        for name, source in ((_STATE, row.state), (_ACTION, row.action), (_TIMESTAMP, row.timestamp)):
            _assert_exact(payload["arrays"][name], source)
        assert payload["meta"] == row.to_meta()

    import h5py

    with h5py.File(path, "r") as handle:
        assert json.loads(handle.attrs["manifest"]) == dataset.to_dict()
        assert json.loads(handle["meta"].attrs["manifest"]) == dataset.to_dict()
        assert sorted(handle.keys()) == ["episode_0000", "episode_0001", "meta"]
        for row in dataset.rows:
            group = handle[f"episode_{row.index:04d}"]
            _assert_exact(group[_STATE][()], row.state)
            _assert_exact(group[_ACTION][()], row.action)
            _assert_exact(group[_TIMESTAMP][()], row.timestamp)
            assert json.loads(group.attrs["meta"]) == row.to_meta()


# ---------------------------------------------------------------------------- LeRobot


@pytest.mark.parametrize("kind", _KINDS)
def test_lerobot_stores_every_row_and_declares_the_metadata_a_reader_needs(tmp_path, kind):
    """A LeRobot dataset is its ``meta/info.json`` as much as its parquet: a training script reads the shape there.

    ``observation.state`` and ``action`` are asserted bit-exact because both are float32 in the file. ``timestamp`` is
    the exception this format makes: it is stored float32, so the row's float64 value survives only to 2.782e-08 s
    (measured over both datasets, 41 frames at 30 Hz), and the test asserts the float32 rounding of the row instead of
    pretending the float64 one is there.
    """
    dataset = _dataset(kind)
    root = write_dataset(dataset, tmp_path, "lerobot")
    assert root == tmp_path
    assert (root / "meta" / "info.json").is_file()
    assert (root / "meta" / "stats.json").is_file()

    info = lerobot.read_info(root)
    assert info["codebase_version"] == "v2.0"
    assert info["robot_type"] == dataset.robot.name
    assert info["total_episodes"] == dataset.num_episodes == 2
    assert info["total_frames"] == dataset.num_frames == 41
    assert info["fps"] == dataset.fps == 30.0
    assert info["total_tasks"] == len(dataset.tasks) == 2
    expected_columns = {_STATE, _ACTION, "timestamp", "frame_index", "episode_index", "index", "task_index"}
    assert set(info["features"]) == expected_columns
    for column, names in ((_STATE, dataset.state_layout.channel_names), (_ACTION, dataset.action_layout.channel_names)):
        feature = info["features"][column]
        assert feature["dtype"] == "float32"
        assert feature["shape"] == [len(names)] == [dataset.state_dim if column == _STATE else dataset.action_dim]
        assert feature["names"] == list(names)
        assert len(feature["names"]) == len(set(feature["names"]))
    for column in expected_columns - {_STATE, _ACTION}:
        assert info["features"][column]["names"] is None

    for row in dataset.rows:
        assert (root / "data" / "chunk-000" / f"episode_{row.index:06d}.parquet").is_file()
        columns = lerobot.read_episode(root, row.index)
        _assert_exact(columns[_STATE], row.state)
        _assert_exact(columns[_ACTION], row.action)
        _assert_exact(columns["timestamp"].reshape(-1), row.timestamp.astype(np.float32))
        assert np.array_equal(columns["frame_index"].reshape(-1), np.arange(row.length, dtype=np.int64))
        assert np.array_equal(columns["episode_index"].reshape(-1), np.full(row.length, row.index, dtype=np.int64))
        assert np.array_equal(columns["task_index"].reshape(-1),
                              np.full(row.length, dataset.task_index(row.task), dtype=np.int64))


def test_lerobot_tasks_and_episodes_jsonl_have_one_line_per_task_and_episode(tmp_path):
    """Both sidecars are line-oriented JSON, so a missing trailing newline or a repeated line changes the count.

    The episode file is what a training script uses to find and split episodes, and the task file is what turns a
    ``task_index`` in a row back into a description - a drifted index is a silently mislabelled dataset.
    """
    dataset = _dataset("joint-relative")
    root = write_dataset(dataset, tmp_path, "lerobot")
    tasks = [json.loads(line) for line in (root / "meta" / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(tasks) == len(dataset.tasks) == 2
    assert [entry["task"] for entry in tasks] == list(dataset.tasks)
    assert [entry["task_index"] for entry in tasks] == [dataset.task_index(task) for task in dataset.tasks]
    episodes = [
        json.loads(line) for line in (root / "meta" / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(episodes) == dataset.num_episodes == 2
    assert [(entry["episode_index"], entry["length"], entry["tasks"]) for entry in episodes] == [
        (row.index, row.length, [row.task]) for row in dataset.rows
    ]


# ---------------------------------------------------------------------------- Zarr


@pytest.mark.parametrize("kind", _KINDS)
def test_zarr_stores_every_row_exactly_and_the_package_that_owns_the_format_agrees(tmp_path, kind):
    """The store is opened by ``zarr`` itself, and what the writer still decides is checked on the files behind it.

    The format is not this code's to get wrong any more, so the assertion that carries weight is no longer "a second
    reader agrees with the first" - it is that the numbers, the manifest, the episode facts and the channel names all
    come back through the library. The three decisions left in ``export.writers.zarr`` are then read off the disk
    rather than believed: the store is v3 (the package's default, since no ``zarr_format`` is passed), each array is
    exactly one chunk file, and each chunk holds exactly the array's own bytes - which is what "uncompressed" means
    when a codec was the alternative.
    """
    dataset = _dataset(kind)
    root = write_dataset(dataset, tmp_path, "zarr")
    assert root == tmp_path
    assert (root / "zarr.json").is_file(), "v3, the package's own default"
    assert not (root / ".zgroup").exists()

    store = _zarr_package().open_group(str(root), mode="r")
    assert store.metadata.zarr_format == 3
    assert dict(store.attrs)["manifest"] == dataset.to_dict()

    for row in dataset.rows:
        group = store[f"episode_{row.index:04d}"]
        assert dict(group.attrs)["meta"] == row.to_meta()
        for name, source in ((_STATE, row.state), (_ACTION, row.action), (_TIMESTAMP, row.timestamp)):
            _assert_exact(np.asarray(group[name][:]), source)
            chunks = _chunks(root / f"episode_{row.index:04d}" / name)
            assert len(chunks) == 1, f"{name} must be one chunk, found {chunks}"
            assert sum(chunk.stat().st_size for chunk in chunks) == source.nbytes, f"{name} must be uncompressed"
        assert np.asarray(group[_TIMESTAMP][:]).dtype == np.dtype("float64")
        for layout, name in ((dataset.state_layout, _STATE), (dataset.action_layout, _ACTION)):
            assert dict(group[name].attrs)["names"] == list(layout.channel_names)
            assert len(set(layout.channel_names)) == layout.dimension


def test_a_v2_store_still_reads_through_the_same_reader(tmp_path):
    """The stores written before the format moved still open: a v2 store, this reader, the same numbers.

    The writer used to hand-write Zarr v2 and the datasets it produced are on disk, so "the library reads both
    versions" is a promise the reader depends on and this test keeps measured. It writes the *old* layout on purpose -
    a ``.zgroup`` and ``.zattrs`` per group, the manifest and the channel names as attributes, one uncompressed chunk
    per array - through the library's own v2 mode, then reads it back with the reader a training script uses.
    """
    dataset = _dataset("ee-absolute")
    root = tmp_path / "v2"
    store = _zarr_package().open_group(str(root), mode="w", zarr_format=2)
    store.attrs["manifest"] = json.loads(json.dumps(dataset.to_dict(), default=str))
    for row in dataset.rows:
        group = store.create_group(f"episode_{row.index:04d}")
        group.attrs["meta"] = json.loads(json.dumps(row.to_meta(), default=str))
        for name, source, names in (
            (_STATE, row.state, list(dataset.state_layout.channel_names)),
            (_ACTION, row.action, list(dataset.action_layout.channel_names)),
            (_TIMESTAMP, row.timestamp, None),
        ):
            array = group.create_array(
                name, shape=source.shape, dtype=source.dtype, chunks=source.shape, compressors=None,
                attributes={"names": names},
            )
            array[:] = source

    assert (root / ".zgroup").is_file() and not (root / "zarr.json").exists()
    assert read_dataset(root, "zarr").to_dict() == dataset.to_dict()
    stored = read_dataset(root, "zarr")
    for row, back in zip(dataset.rows, stored.rows, strict=True):
        _assert_exact(back.state, row.state)
        _assert_exact(back.action, row.action)
        _assert_exact(back.timestamp, row.timestamp)


def test_zarr_refuses_a_directory_of_somebody_elses_files(tmp_path):
    """Refuses to write into a directory that holds files and is not a store, and leaves those files alone.

    ``zarr`` in write mode clears its store, and the directory *is* the store, so the writer is destructive by
    construction. That is the right behaviour for a dataset being re-exported over itself and the wrong one for a
    directory named by accident - a run directory, a home directory, a path with a typo in it - so the refusal is
    asserted *and* the files are asserted to still be there afterwards, because a message that arrives after the
    deletion is no better than the deletion.
    """
    dataset = _dataset("joint-relative")
    root = tmp_path / "somewhere"
    root.mkdir()
    notes = root / "notes.txt"
    notes.write_text("not a dataset\n", encoding="utf-8")

    with pytest.raises(ExportError) as excinfo:
        write_dataset(dataset, root, "zarr")
    assert excinfo.value.setting == "zarr"
    assert "not a Zarr store" in str(excinfo.value)
    assert notes.read_text(encoding="utf-8") == "not a dataset\n"


def test_zarr_replaces_a_store_it_wrote_rather_than_adding_to_it(tmp_path):
    """Re-exporting into a store's own directory replaces it: a smaller dataset leaves no stale episode behind.

    The failure this pins is the quiet one - a second export of one episode into a directory that held two leaves an
    ``episode_0001`` nobody wrote this time, and the reader then hands a training script episodes from two different
    exports as if they were one dataset.
    """
    root = tmp_path / "zarr"
    write_dataset(_dataset("joint-relative"), root, "zarr")
    # Sorted: the order a store lists its own groups in is the store's, not the writer's, so an assertion on the
    # sequence would be an assertion about the filesystem.
    assert sorted(name for name, _ in _zarr_package().open_group(str(root), mode="r").groups()) == [
        "episode_0000",
        "episode_0001",
    ]

    smaller = build_dataset(
        [_episode(0, 12, 3, task="single")], _robot(), ActionSpace.JOINT, ActionRepresentation.RELATIVE, chunk_size=8
    )
    write_dataset(smaller, root, "zarr")
    store = _zarr_package().open_group(str(root), mode="r")
    assert sorted(name for name, _ in store.groups()) == ["episode_0000"]
    assert read_dataset(root, "zarr").to_dict() == smaller.to_dict()


# ---------------------------------------------------------------------------- the registry


def test_writer_for_refuses_an_unknown_format_naming_the_registered_ones():
    """A wrong format name is a typo at a command line, so the message has to be the list of the right ones."""
    assert sorted(WRITERS) == _FORMATS
    with pytest.raises(ExportError) as excinfo:
        writer_for("parquet")
    assert excinfo.value.setting == "format"
    assert "unknown file format 'parquet'" in str(excinfo.value)
    for name in _FORMATS:
        assert name in str(excinfo.value)


@pytest.mark.parametrize("file_format", _FORMATS)
def test_write_dataset_creates_the_parent_directory_when_it_is_missing(tmp_path, file_format):
    """The export path is chosen by whoever runs it, so a missing directory is the common case rather than an error."""
    dataset = _dataset("joint-relative")
    root = tmp_path / "missing" / "nested" / file_format
    assert not root.exists()
    written = Path(write_dataset(dataset, root, file_format))
    assert root.is_dir()
    assert written.exists()


@pytest.mark.parametrize("kind", _KINDS)
def test_every_writer_stores_the_same_manifest(tmp_path, kind):
    """Three formats, one provenance record: a dataset whose channel names differ between copies cannot be joined.

    Each is read back the way that format exposes it - an HDF5 attribute, a sidecar JSON file, a group attribute - and
    all three are compared to ``Dataset.to_dict()``, so the equality is against the dataset rather than between the
    writers.
    """
    dataset = _dataset(kind)
    expected = dataset.to_dict()

    hdf5_path = write_dataset(dataset, tmp_path / "hdf5", "hdf5")
    from_hdf5 = hdf5.read_episode(hdf5_path, 0)[0]

    lerobot_root = write_dataset(dataset, tmp_path / "lerobot", "lerobot")
    from_lerobot = json.loads((lerobot_root / "meta" / "open_scaling_law.json").read_text(encoding="utf-8"))

    zarr_root = write_dataset(dataset, tmp_path / "zarr", "zarr")
    from_zarr = dict(_zarr_package().open_group(str(zarr_root), mode="r").attrs)["manifest"]

    assert from_hdf5 == expected
    assert from_lerobot == expected
    assert from_zarr == expected
    assert from_hdf5["reconstruction"] == from_lerobot["reconstruction"] == from_zarr["reconstruction"]

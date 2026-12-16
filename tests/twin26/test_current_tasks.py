"""Checks for single-version dispatch, input integrity and task provenance."""
import hashlib
import json
from collections import Counter
from dataclasses import replace

import pytest

from scripts import bench
from sensetwin.envs.sim2real_bench import all_tasks, current, resolve_task
from sensetwin.envs.sim2real_bench.catalog import TASKS_PATH, native_task_code
from sensetwin.paths import REPO_ROOT


def test_every_suite_uses_only_current_ids():
    tasks = all_tasks()
    assert len(tasks) == 26
    assert Counter(t.embodiment for t in tasks.values()) == {"franka_robotiq": 16, "piper_neote": 10}
    assert resolve_task("O03").embodiment == "piper_neote"
    assert [t.code for t in tasks.values() if t.mode == "replay"] == ["O04"]
    for task_id, task in tasks.items():
        assert resolve_task(task.code) == resolve_task(task_id) == task
        assert native_task_code(task_id) == task.code
        assert task.version and task.scope
    tracks = [tid for file in TASKS_PATH.parent.glob("track_*.json") for tid in current.read(file)["tasks"]]
    assert sorted(tracks) == sorted(tasks)
    assert sorted(current.read(TASKS_PATH.with_name("main_table1_16gpus.json"))["tasks"]) == sorted(tasks)


@pytest.mark.parametrize("old_id", [
    "3d_02_hang_mug", "3d_05_tulip_vase", "aud_02_pill_counting", "aud_04_spatula_scrape",
    "tac_02_automotive_connector", "omni_03_snap_lock_lunchbox", "omni_01_fake",
])
def test_no_number_based_aliases(old_id):
    with pytest.raises(KeyError):
        resolve_task(old_id)
    with pytest.raises(ValueError):
        native_task_code(old_id)


def test_repository_sources_match_input_lock():
    entries = current.read(current.LOCK)
    assert {key.split("/")[0] for key in entries} == {"audio", "geometry", "team", "native"}
    for source, fingerprint, *_ in entries.values():
        if source.startswith("@repo/"):
            data = (REPO_ROOT / source.removeprefix("@repo/")).read_bytes().replace(b"\r\n", b"\n")
            assert hashlib.sha256(data).hexdigest() == fingerprint, source


def test_missing_changed_or_unlisted_inputs(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"team/file": ["input", hashlib.sha256(b"current").hexdigest()]}))
    monkeypatch.setattr(current, "LOCK", lock)
    path = tmp_path / "team/file"
    path.parent.mkdir()
    with pytest.raises(ValueError):
        current.verify(tmp_path, {"team"})
    path.write_bytes(b"obsolete")
    with pytest.raises(ValueError):
        current.verify(tmp_path, {"team"})
    path.write_bytes(b"current")
    assert current.verify(tmp_path, {"team"}) == {"team": 1}
    with pytest.raises(ValueError):
        current.verify(tmp_path, {"native"})
    (path.parent / "old.py").touch()
    copy = current.copy_inputs("team", tmp_path, tmp_path / "work")
    assert sorted(p.name for p in copy.iterdir()) == ["file"]


def test_playback_cannot_be_collected(tmp_path):
    out = tmp_path / "episode"
    with pytest.raises(SystemExit) as exc:
        bench.main(["collect", "O04", "--out-dir", str(out)])
    assert exc.value.code == 2 and not out.exists()
    with pytest.raises(ValueError, match="playback"):
        resolve_task("O04").run(out, case=1)


@pytest.mark.parametrize("passed", [False, True, None])
def test_result_is_preserved_and_cannot_be_reused(tmp_path, monkeypatch, passed):
    root = tmp_path / "inputs"
    root.mkdir()
    out = tmp_path / "episode"
    task = resolve_task("O03" if passed is None else "T06")
    monkeypatch.setattr(current, "verify", lambda *args: None)
    monkeypatch.setattr(current, "mechanical", lambda *args: passed)
    with pytest.raises(ValueError, match="current"):
        replace(task, version="retired").run(out, root=root)
    with pytest.raises(ValueError, match="outside"):
        task.run(root / "run", root=root)
    with pytest.raises(ValueError, match="non-negative"):
        task.run(out, root=root, case=-1)
    result = task.run(out, root=root, case=1)
    assert result == current.read(out / "result.json")
    assert result["passed"] is passed and result["version"] == task.version
    with pytest.raises(FileExistsError):
        task.run(out, root=root)


def test_formal_data_requires_version_and_train_split(tmp_path):
    import h5py
    from sensetwin.learning.twin26.contracts import DatasetContractError
    from sensetwin.learning.twin26.data_manifest import require_current_dataset

    path = tmp_path / "data.h5"
    task = resolve_task("A04")

    def archive(tid, version, split):
        data = {"source": {"task_id": tid, "task_version": version},
                "sim2real_contract": {"collection_split": split}}
        with h5py.File(path, "w") as f:
            f.create_group("meta").attrs["manifest"] = json.dumps(data)
        require_current_dataset(path)

    archive(task.task_id, task.version, "train")
    for tid, version, split in [
        (task.task_id, "retired", "train"), (task.task_id, None, "train"),
        (task.task_id, task.version, "test"), ("aud_04_spatula_scrape", task.version, "train"),
        (resolve_task("O04").task_id, resolve_task("O04").version, "train"),
    ]:
        with pytest.raises(DatasetContractError):
            archive(tid, version, split)

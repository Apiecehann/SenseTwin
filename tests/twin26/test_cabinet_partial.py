"""Verify that a cabinet diagnostic cannot be mistaken for a completed pilot."""

import json
import h5py
import pytest
from sensetwin.envs.sim2real_bench import resolve_task
from sensetwin.envs.sim2real_bench.current import digest, LOCK
from sensetwin.envs.sim2real_bench.multimodal.archive import CABINET_SCHEMA, readback
from sensetwin.envs.sim2real_bench.multimodal.cabinet_data import CabinetDataset, cabinet_archive
from sensetwin.learning.twin26.data_manifest import DatasetContractError, require_current_dataset


def test_d04_diagnostic_never_reads_as_complete(tmp_path):
    task = resolve_task("D04")
    file = tmp_path / "cabinet.h5"
    meta = dict(
        schema=CABINET_SCHEMA,
        space="cabinet_diagnostic",
        optical_failure="retained",
        observation_phase="pre_action",
        sim2real_contract=dict(collection_split="pilot"),
        source=dict(code="D04", task_id=task.task_id, task_version=task.version, lock_sha256=digest(LOCK)),
    )
    with h5py.File(file, "w") as h:
        h.attrs["manifest"] = json.dumps(meta)
    with pytest.raises(ValueError, match="archive source"):
        readback(file)
    with pytest.raises(ValueError, match="failure evidence"):
        readback(file, cabinet_failure="different")
    with pytest.raises(DatasetContractError):
        require_current_dataset(file)
    with h5py.File(file, "a") as h:
        meta.pop("optical_failure")
        h.attrs["manifest"] = json.dumps(meta)
    with pytest.raises(ValueError, match="Expected a D04 diagnostic"):
        CabinetDataset(file)


@pytest.mark.parametrize(
    "stage,reason",
    [("incomplete", "incomplete camera"), ("pilot_readback", "outside the finite-element model range")],
)
def test_diagnostic_requires_optical_failure(tmp_path, stage, reason):
    rec = dict(code="D04", stage=stage, episodes=dict(left=dict(loadable=False, error=reason)))
    with pytest.raises(ValueError, match="original D04"):
        cabinet_archive(tmp_path / "left", rec, tmp_path / "diagnostic")
    assert not (tmp_path / "diagnostic").exists()

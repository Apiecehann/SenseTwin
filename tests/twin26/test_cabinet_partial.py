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


def test_d04_per_pad_recovery_keeps_original_indices(monkeypatch):
    import numpy as np
    from sensetwin.envs.sim2real_bench.multimodal import cabinet_optics as optics

    raw = np.array(
        [[0, 0, 1, 0, 2], [1, 0, 2, 0, 3], [1, 1, 3, 0, 5], [3, 0, 4, 0, 8], [3, 1, 5, 0, 9]], dtype=float
    )
    failures = [dict(step=1, pad=0)]
    before = raw.copy()

    def inspect(rows, n, side, device):
        if side == 0:
            assert n == 3 and rows[:, 0].tolist() == [0, 2] and rows[:, 4].tolist() == [2, 8]
        else:
            assert n == 4 and rows[:, 0].tolist() == [1, 3] and rows[:, 4].tolist() == [5, 9]
        return None, None, None

    monkeypatch.setattr(optics, "xense_frames", inspect)
    l = optics.render_recovered(raw, 4, 0, failures, "cpu")[0]
    r = optics.render_recovered(raw, 4, 1, failures, "cpu")[0]
    assert l.tolist() == [0, 2, 3] and r.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(raw, before)
    with pytest.raises(ValueError, match="failure index"):
        optics.valid_steps(4, 0, failures * 2)
    with pytest.raises(ValueError, match="failure index"):
        optics.valid_steps(4, 0, [dict(step=-1, pad=0)])


def test_d04_diagnostic_detects_row_replacement_and_wrong_clock(tmp_path):
    import numpy as np
    from sensetwin.envs.sim2real_bench.multimodal import cabinet_optics as optics

    with h5py.File(tmp_path / "diagnostic.h5", "w") as h:
        e = h.create_group("episode_0000")
        e["timestamp"] = np.arange(3) / 30
        e["native/normal_load_N"] = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 0.0]])
        e["native/phase"] = np.array([b"pull_60", b"pull_73", b"pull_73"])
        g = e.create_group(optics.GROUP)
        audit = dict(
            loaded_frames_by_pad=[2, 2],
            failures=[dict(pad=0, step=1, phase="pull_73", load_N=2.0, error=optics.RANGE_ERROR)],
        )
        g.attrs.update(
            schema=optics.SCHEMA,
            parent_sha256="abc",
            audit=json.dumps(audit),
            hardware_calibrated=False,
            source="G1_FEM_Xense_Taxim",
            assumed_shoe_radius_mm=100.0,
        )
        for i, name in enumerate(optics.SINGLE):
            p = g.create_group(name)
            steps = optics.valid_steps(3, i, audit["failures"])
            p["step"] = steps
            p["peak_mm"] = np.array([0.0, 0.2]) if i == 0 else np.array([0.1, 0.1, 0.0])
            p.create_dataset("reference", (224, 224, 3), dtype="u1")
            for key in ("values", "diff"):
                p.create_dataset(key, (len(steps), 224, 224, 3), dtype="u1")

        idx, _ = optics.verify_index(e, "abc")
        assert idx == {"pad_left": {0: 0, 2: 1}, "pad_right": {0: 0, 1: 1, 2: 2}}
        with pytest.raises(ValueError, match="provenance"):
            optics.verify_index(e, "wrong")
        g["pad_left/step"][1] = 1
        with pytest.raises(ValueError, match="Misaligned"):
            optics.verify_index(e, "abc")
        g["pad_left/step"][1] = 2
        e["native/phase"][1] = b"pull_86"
        with pytest.raises(ValueError, match="exclusion"):
            optics.verify_index(e, "abc")

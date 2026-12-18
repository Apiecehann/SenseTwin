"""Archive validation and conservation of measured contact work."""
from dataclasses import replace

import pytest

from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_measures import (
    FIELDS, merge_measures, run_measures,
)
from tests.sensors.audio.test_automatic_contact_acoustics import capture
from tests.sensors.audio.test_automatic_contact_substep_friction import (
    _save_capture, _summary, _write_sidecar,
)
from tests.sensors.audio.test_automatic_contact_v4_io import _read, _rewrite


def _archive(tmp_path):
    pair = replace(_summary(), rolling_work_j=0.01, spin_work_j=0.0,
                   rolling_speed_rad_s=2.0, spin_speed_rad_s=3.0)
    captures = (capture(0, pair),)
    path, _ = _save_capture(tmp_path, captures)
    sidecar = tmp_path / "contact_substeps.npz"
    _write_sidecar(sidecar, captures)
    return path, sidecar, pair


def test_v6_measured_zero_and_nonzero_roundtrip(tmp_path):
    path, _, pair = _archive(tmp_path)
    reader = open_automatic_contacts(path)
    assert reader.schema_version == 6
    batch, = reader.iter_batches()
    assert batch.pair_summaries == (pair,)
    arrays = batch.substep_forces
    assert arrays["rolling_work_j"].sum() == pytest.approx(0.01)
    assert arrays["spin_work_j"].sum() == 0.0
    assert (arrays["rolling_speed_rad_s"] == 2.0).all()
    assert (arrays["spin_speed_rad_s"] == 3.0).all()


def test_v5_summary_is_rejected(tmp_path):
    path, _, _ = _archive(tmp_path)
    header, rows = _read(path)
    header["schema_version"] = 5
    header["array_widths"]["pair_summaries"] = 23
    for key in FIELDS:
        header["pair_summary_units"].pop(key)
    rows["pair_summaries"] = rows["pair_summaries"][:, :23]
    _rewrite(path, header, rows)
    with pytest.raises(ValueError, match="schema_version"):
        open_automatic_contacts(path)


@pytest.mark.parametrize("version", [1, 2])
def test_partial_substeps_are_rejected(tmp_path, version):
    path, sidecar, _ = _archive(tmp_path)
    header, rows = _read(sidecar)
    header.update(schema_version=version, row_bytes=88)
    for key in FIELDS:
        header["fields"].pop(key)
        rows.pop(key)
    _rewrite(sidecar, header, rows)
    with pytest.raises(ValueError, match="schema|manifest fields"):
        open_automatic_contacts(path)


@pytest.mark.parametrize("field", ["rolling_work_j", "spin_work_j"])
def test_mismatched_measured_work_is_rejected(tmp_path, field):
    path, sidecar, _ = _archive(tmp_path)
    header, rows = _read(sidecar)
    rows[field][0] += 0.01
    _rewrite(sidecar, header, rows)
    with pytest.raises(ValueError, match=field):
        tuple(open_automatic_contacts(path).iter_batches())


def test_declared_measures_cannot_be_truncated(tmp_path):
    path, _, _ = _archive(tmp_path)
    header, rows = _read(path)
    rows["pair_summaries"] = rows["pair_summaries"][:, :23]
    _rewrite(path, header, rows)
    with pytest.raises(ValueError, match="width"):
        tuple(open_automatic_contacts(path).iter_batches())


def test_work_is_counted_once_and_speed_follows_normal_impulse():
    a = replace(_summary(), rolling_work_j=0.1, rolling_speed_rad_s=1.0)
    b = replace(a, normal_impulse_ns=0.06, rolling_speed_rad_s=3.0)
    combined = merge_measures(a, b)
    assert combined["rolling_work_j"] == pytest.approx(0.2)
    assert combined["rolling_speed_rad_s"] == pytest.approx(2.5)
    assert run_measures(a, True)["rolling_work_j"] == 0.1
    assert run_measures(a, False)["rolling_work_j"] == 0.0


@pytest.mark.parametrize("field", ["member_motion", "pair_summary_occupancy"])
def test_missing_batch_evidence_is_rejected(tmp_path, field):
    path, _, _ = _archive(tmp_path)
    header, rows = _read(path)
    header["batches"][0].pop(field)
    _rewrite(path, header, rows)
    with pytest.raises(ValueError, match=field):
        tuple(open_automatic_contacts(path).iter_batches())


@pytest.mark.parametrize("field", FIELDS)
def test_summary_requires_each_measured_value(field):
    pair = _summary()
    data = vars(pair).copy()
    del data[field]
    with pytest.raises(TypeError, match=field):
        type(pair)(**data)

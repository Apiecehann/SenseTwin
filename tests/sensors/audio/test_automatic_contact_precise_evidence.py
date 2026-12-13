"""Exact occupancy and representative-impact evidence contracts."""
from __future__ import annotations

from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_io import (
    load_automatic_contacts, save_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_io_validation import (
    PAIR_SUMMARY_UNITS,
)
from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from sensetwin.sim.backends.newton_contact_accumulator import (
    PairAcousticAccumulator,
)
from tests.sensors.audio.automatic_contact_fixtures import batch
from tests.sensors.audio.test_automatic_contact_apply import cfg
from tests.sensors.audio.test_automatic_contact_io import _summary
from tests.sim.test_newton_contact_accumulator import (
    _contacts, _model, _pair, _state,
)


def _exact(**changes):
    values = dict(
        occupancy_packed_bits=0b0111,
        first_contact_normal_impulse_ns=0.1)
    values.update(changes)
    return _summary(**values)


def test_missing_legacy_evidence_has_explicit_compatibility_markers():
    summary = _summary()
    assert summary.compatibility_markers == (
        "occupancy_mask_missing", "first_contact_impulse_missing")
    assert _exact().compatibility_markers == ()


@pytest.mark.parametrize("changes, message", [
    ({"occupancy_packed_bits": -1}, "nonnegative bits"),
    ({"occupancy_packed_bits": True}, "integer"),
    ({"occupancy_packed_bits": 1 << 4}, "exceeds"),
    ({"occupancy_packed_bits": 0b1111}, "count"),
    ({"occupancy_packed_bits": 0b1011}, "ordering"),
    ({"first_contact_normal_impulse_ns": -0.1}, "nonnegative"),
    ({"first_contact_normal_impulse_ns": 0.3}, "exceeds"),
    ({"world": -1}, "nonnegative"),
    ({"shape0": 1, "shape1": 0}, "canonical"),
])
def test_invalid_exact_evidence_is_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        _exact(**changes)


def test_schema_v3_roundtrip_preserves_bits_and_representative_impulse(
        tmp_path):
    item = batch(0)
    item.pair_summaries = (_exact(),)
    path = tmp_path / "exact.sensetwin"
    save_automatic_contacts(cfg(), (item,), path)
    artifact = load_automatic_contacts(path)
    restored = artifact.batches[0].pair_summaries[0]
    assert restored == _exact()
    assert artifact.manifest["schema_version"] == 3
    assert artifact.manifest["batches"][0]["pair_summary_occupancy"] == [7]
    assert artifact.manifest["pair_summary_units"] == PAIR_SUMMARY_UNITS
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz"))) as arrays:
            assert arrays["pair_summaries"].shape == (1, 24)
            assert arrays["pair_summaries"][0, 23] == pytest.approx(0.1)


def test_schema_v2_roundtrip_marks_missing_exact_evidence(tmp_path):
    item = batch(0)
    item.pair_summaries = (_exact(),)
    path = tmp_path / "legacy.sensetwin"
    save_automatic_contacts(cfg(), (item,), path)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        with np.load(BytesIO(archive.read("arrays.npz"))) as payload:
            arrays = {name: payload[name] for name in payload.files}
    manifest["schema_version"] = 2
    manifest["array_widths"]["pair_summaries"] = 23
    manifest["pair_summary_units"] = {
        name: unit for name, unit in PAIR_SUMMARY_UNITS.items()
        if name not in ("occupancy_packed_bits",
                        "first_contact_normal_impulse_ns")}
    manifest["batches"][0].pop("pair_summary_occupancy")
    arrays["pair_summaries"] = arrays["pair_summaries"][:, :23]
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr("arrays.npz", stream.getvalue())
    summary = load_automatic_contacts(path).batches[0].pair_summaries[0]
    assert summary.normal_impulse_ns == pytest.approx(0.2)
    assert summary.occupancy_packed_bits is None
    assert summary.first_contact_normal_impulse_ns is None
    assert summary.compatibility_markers == (
        "occupancy_mask_missing", "first_contact_impulse_missing")


def test_accumulator_records_first_substep_sum_and_sparse_packed_bits():
    accumulator = PairAcousticAccumulator("cpu", 2)
    accumulator.bind(_model())
    state = _state()
    try:
        first = _contacts(
            [(0, 1), (1, 0)],
            [(0, 0, -10, 0, 0, 0), (0, 0, 20, 0, 0, 0)],
            normals=[(0, 0, 1), (0, 0, -1)])
        accumulator.capture(first, state, 0, 0.1)
        accumulator.capture(_pair(force=(0, 0, 100)), state, 3, 0.1)
        accumulator.capture(_contacts([], []), state, 35, 0.1)
        summary = accumulator.read_summary().summaries[0]
        assert summary.occupancy_packed_bits == (1 << 0) | (1 << 3)
        assert summary.first_contact_normal_impulse_ns == pytest.approx(3.0)
        assert summary.normal_impulse_ns == pytest.approx(13.0)
        assert summary.first_closing_speed_m_s == pytest.approx(0.0)
    finally:
        accumulator.close()


def test_accumulator_packs_bits_across_word_boundary_and_rejects_overflow():
    accumulator = PairAcousticAccumulator(
        "cpu", 1, occupancy_substep_capacity=33)
    accumulator.bind(_model())
    try:
        accumulator.capture(_pair(), _state(), 32, 0.1)
        summary = accumulator.read_summary().summaries[0]
        assert summary.occupancy_packed_bits == 1 << 32
        accumulator.capture(_pair(), _state(), 0, 0.1)
        with pytest.raises(ValueError, match="strictly increase"):
            accumulator.capture(_pair(), _state(), 0, 0.1)
        small = PairAcousticAccumulator(
            "cpu", 1, occupancy_substep_capacity=1)
        small.bind(_model())
        try:
            with pytest.raises(ValueError, match="mask capacity"):
                small.capture(_pair(), _state(), 1, 0.1)
        finally:
            small.close()
    finally:
        accumulator.close()

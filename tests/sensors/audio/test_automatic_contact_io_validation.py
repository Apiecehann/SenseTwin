"""Focused schema-v2 pair-summary and legacy compatibility validation."""
from __future__ import annotations

from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.automatic_contact_io import (
    load_automatic_contacts, save_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_io_validation import (
    _BASE_UNITS, PAIR_SUMMARY_UNITS, UNITS,
)
from tests.sensors.audio.automatic_contact_fixtures import batch, contact
from tests.sensors.audio.test_automatic_contact_apply import cfg
from tests.sensors.audio.test_automatic_contact_io import _summary

_DRIFT_FIELDS = ("graph_rotation_drift_deg", "graph_normal_drift_deg",
                 "graph_position_drift_m")


def _capture():
    item = batch(0, (contact(),))
    item.pair_summaries = (_summary(),)
    return item


def _save(tmp_path, captures=None, settings=None):
    path = tmp_path / "contacts.sensetwin"
    save_automatic_contacts(settings or cfg(), captures or (_capture(),), path)
    return path


def _read(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        with np.load(BytesIO(archive.read("arrays.npz"))) as payload:
            arrays = {name: payload[name] for name in payload.files}
    return manifest, arrays


def _write(path, manifest, arrays):
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest).encode())
        archive.writestr("arrays.npz", stream.getvalue())


def _mutate(path, changes):
    manifest, arrays = _read(path)
    values = arrays["pair_summaries"].copy()
    for column, value in changes.items():
        values[0, column] = value
    arrays["pair_summaries"] = values
    _write(path, manifest, arrays)


def _legacy_version(path, version):
    manifest, arrays = _read(path)
    manifest["schema_version"] = version
    manifest["units"] = _BASE_UNITS if version == 1 else UNITS
    _drop_drift_fields(manifest)
    if version == 1:
        manifest.pop("array_widths")
        manifest["batches"][0].pop("pair_summary_count")
        arrays.pop("pair_summaries")
    else:
        manifest["array_widths"] = {
            **manifest["array_widths"], "pair_summaries": 23}
        manifest["pair_summary_units"] = {
            name: unit for name, unit in PAIR_SUMMARY_UNITS.items()
            if name not in ("occupancy_packed_bits",
                            "first_contact_normal_impulse_ns")}
        arrays["pair_summaries"] = arrays["pair_summaries"][:, :23]
    return manifest, arrays


def _drop_drift_fields(manifest):
    for values in (manifest["policy"]["values"],
                   manifest["cfg"]["policy_values"]):
        for name in _DRIFT_FIELDS:
            values.pop(name)


def _assert_drift_defaults(artifact):
    policy = artifact.manifest["policy"]
    assert policy.graph_rotation_drift_deg == 15.0
    assert policy.graph_normal_drift_deg == 10.0
    assert policy.graph_position_drift_m is None
    restored = artifact.cfg.runtime_policy()
    assert restored.graph_rotation_drift_deg == 15.0
    assert restored.graph_normal_drift_deg == 10.0
    assert restored.graph_position_drift_m is None


def test_schema_v1_loads_without_inventing_pair_summaries(tmp_path):
    path = _save(tmp_path)
    manifest, arrays = _legacy_version(path, 1)
    _write(path, manifest, arrays)
    artifact = load_automatic_contacts(path)
    assert artifact.batches[0].pair_summaries == ()
    assert artifact.cfg.summary_capacity == 4096
    assert artifact.manifest["policy"].impact_closing_speed_m_s == 0.05
    _assert_drift_defaults(artifact)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_missing_graph_drift_fields_use_policy_defaults(tmp_path, version):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    if version < 3:
        manifest, arrays = _legacy_version(path, version)
    else:
        _drop_drift_fields(manifest)
    _write(path, manifest, arrays)
    _assert_drift_defaults(load_automatic_contacts(path))


@pytest.mark.parametrize("changes, message", [
    ({6: 5}, "occupancy"),
    ({7: 3, 8: 1}, "ordering"),
    ({7: 4}, "ordering"),
    ({9: 2}, "absence"),
    ({6: 2, 7: 1, 8: 2, 9: 0}, "absence"),
    ({22: 0.5}, "unit"),
    ({10: -1.0}, "nonnegative"),
    ({14: -1.0}, "nonnegative"),
    ({15: -1.0}, "nonnegative"),
    ({6: 1.5}, "integers"),
    ({3: 1, 4: 0}, "canonical"),
])
def test_invalid_pair_summary_measurements_are_rejected(
        tmp_path, changes, message):
    path = _save(tmp_path)
    _mutate(path, changes)
    with pytest.raises(ValueError, match=message):
        load_automatic_contacts(path)


@pytest.mark.parametrize("change, message", [
    ("shape_world", "shape world"),
    ("body_world", "body world"),
    ("shape_body", "body is out of bounds"),
])
def test_pair_summary_identity_maps_are_validated(tmp_path, change, message):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    record = manifest["batches"][0][change]
    key = "1" if change != "body_world" else "11"
    record[key] = 99 if change == "shape_body" else 1
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match=message):
        load_automatic_contacts(path)


def test_pair_summary_shape_id_must_exist(tmp_path):
    path = _save(tmp_path)
    _mutate(path, {4: 99})
    with pytest.raises(ValueError, match="out of bounds"):
        load_automatic_contacts(path)


def test_pair_summary_rows_require_matching_sequence_and_sample(tmp_path):
    path = _save(tmp_path)
    _mutate(path, {1: 1})
    with pytest.raises(ValueError, match="sequence"):
        load_automatic_contacts(path)
    path = _save(tmp_path)
    _mutate(path, {0: 99})
    with pytest.raises(ValueError, match="unclaimed"):
        load_automatic_contacts(path)


def test_duplicate_pair_summaries_are_rejected(tmp_path):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_summaries"] = np.repeat(arrays["pair_summaries"], 2, axis=0)
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match="duplicate|occupancy count"):
        load_automatic_contacts(path)


def test_pair_summary_capacity_is_validated_on_load(tmp_path):
    settings = cfg()
    settings.summary_capacity = 2
    first = _capture()
    first.pair_summaries = (_summary(), _summary(shape0=1, shape1=2))
    path = _save(tmp_path, (first,), settings)
    manifest, arrays = _read(path)
    manifest["cfg"]["summary_capacity"] = 1
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match="capacity"):
        load_automatic_contacts(path)


def test_schema_v2_requires_pair_summary_array(tmp_path):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    arrays.pop("pair_summaries")
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match="missing"):
        load_automatic_contacts(path)


@pytest.mark.parametrize("field", ["array_widths", "pair_summary_units"])
def test_pair_summary_schema_metadata_is_validated(tmp_path, field):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    manifest[field]["pair_summaries" if field == "array_widths"
                  else "normal_impulse_ns"] = "wrong"
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match="widths|units"):
        load_automatic_contacts(path)


@pytest.mark.parametrize("values", [
    {"impact_closing_speed_m_s": 0.0},
    {"impact_normal_impulse_ns": -1.0},
    {"macro_separation_s": 0.0},
    {"friction_slip_epsilon_m_s": -0.1},
    {"graph_rotation_drift_deg": 0.0},
    {"graph_normal_drift_deg": -1.0},
    {"graph_position_drift_m": 0.0},
])
def test_new_configuration_values_are_validated(values):
    settings = cfg()
    for name, value in values.items():
        setattr(settings, name, value)
    with pytest.raises(ValueError):
        settings.runtime_policy()


@pytest.mark.parametrize("name,value", [
    ("graph_rotation_drift_deg", 0.0),
    ("graph_normal_drift_deg", -1.0),
    ("graph_position_drift_m", 0.0),
])
@pytest.mark.parametrize("location", ["policy", "cfg"])
def test_invalid_artifact_graph_drift_is_rejected(
        tmp_path, name, value, location):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    values = (manifest["policy"]["values"] if location == "policy"
              else manifest["cfg"]["policy_values"])
    values[name] = value
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match=name):
        load_automatic_contacts(path)


def test_empty_summary_occupancy_convention_is_accepted():
    summary = _summary(
        occupied_substeps=0, first_occupied_substep=-1,
        last_occupied_substep=-1, longest_absent_substeps=4)
    assert summary.occupied_substeps == 0


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_automatic_contact_cfg_rejects_invalid_capacity(capacity):
    values = cfg().__dict__.copy()
    values["summary_capacity"] = capacity
    with pytest.raises(ValueError, match="summary_capacity"):
        AutomaticContactCfg(**values)

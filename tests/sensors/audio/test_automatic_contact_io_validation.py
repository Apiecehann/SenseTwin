"""Focused schema-v6 pair-summary evidence validation."""
from __future__ import annotations

from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from tests.sensors.audio.automatic_contact_reader_fixtures import (
    load_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    save_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_io_validation import (
    SCHEMA_VERSION,
)
from tests.sensors.audio.automatic_contact_fixtures import batch, contact
from tests.sensors.audio.test_automatic_contact_apply import cfg
from tests.sensors.audio.test_automatic_contact_v4_io import (
    _impact, _read, _rewrite, _roundtrip, _summary,
)

def _capture():
    item = batch(0, (contact(),))
    item.pair_summaries = (_summary(),)
    return item


def _save(tmp_path, captures=None, settings=None):
    path = tmp_path / "contacts.sensetwin"
    save_automatic_contacts(settings or cfg(), captures or (_capture(),),
                               path)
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


def _ordered_captures():
    return tuple(batch(index, time_s=(index + 1) * 0.01)
                 for index in range(3))


def _reorder_batches(path, captures, permutation):
    manifest, arrays = _read(path)
    counts = {
        "contacts": tuple(len(item.contacts) for item in captures),
        "contact_poses": tuple(len(item.contact_body_poses)
                               for item in captures),
        "event_poses": tuple(len(item.event_body_poses) for item in captures),
        "pair_summaries": tuple(len(item.pair_summaries)
                                for item in captures),
        "pair_impact_runs": tuple(len(item.pair_impact_runs)
                                  for item in captures),
    }
    for name, values in tuple(arrays.items()):
        chunks, offset = [], 0
        for count in counts[name]:
            chunks.append(values[offset:offset + count])
            offset += count
        arrays[name] = np.concatenate(
            [chunks[index] for index in permutation], axis=0)
    _update_order(manifest, captures, permutation)
    _write(path, manifest, arrays)


def _update_order(manifest, captures, permutation):
    manifest["batches"] = [manifest["batches"][index]
                           for index in permutation]
    ordered = [captures[index] for index in permutation]
    for name in ("sample_index", "capture_sequence"):
        manifest[f"first_{name}"] = getattr(ordered[0], name)
        manifest[f"last_{name}"] = getattr(ordered[-1], name)


@pytest.mark.parametrize("permutation", [(1, 0, 2), (2, 1, 0)])
def test_swapped_or_reversed_artifact_batches_are_rejected(
        tmp_path, permutation):
    captures = _ordered_captures()
    path = _save(tmp_path, captures)
    _reorder_batches(path, captures, permutation)
    with pytest.raises(ValueError, match="out of order"):
        load_automatic_contacts(path)


@pytest.mark.parametrize("name", ["sample_index", "capture_sequence"])
@pytest.mark.parametrize("endpoint", ["first", "last"])
def test_artifact_endpoint_metadata_must_match_batches(
        tmp_path, name, endpoint):
    path = _save(tmp_path, _ordered_captures())
    manifest, arrays = _read(path)
    manifest[f"{endpoint}_{name}"] += 1
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match="endpoint metadata"):
        load_automatic_contacts(path)


def test_v6_schema_and_policy_are_explicit():
    assert SCHEMA_VERSION == 6


@pytest.mark.parametrize("changes, message", [
    ({6: 5}, "occupancy"),
    ({7: 3, 8: 1}, "ordering"),
    ({7: 4}, "ordering"),
    ({9: 2}, "absence"),
    ({6: 2, 7: 1, 8: 2, 9: 0}, "absence"),
    ({22: 0.5}, "unit"),
    ({10: -1.0}, "non-negative"),
    ({14: -1.0}, "non-negative"),
    ({15: -1.0}, "non-negative"),
        ({6: 1.5}, "occupied substep count"),
    ({3: 1, 4: 0}, "canonical"),
])
def test_invalid_pair_summary_measurements_are_rejected(
        tmp_path, changes, message):
    path = _save(tmp_path)
    _mutate(path, changes)
    with pytest.raises(ValueError, match=message):
        load_automatic_contacts(path)


@pytest.mark.parametrize("normal", [
    (0, 0, 2), (0, 0, 0), (float("nan"), 0, 1), (float("inf"), 0, 1),
    (0, 1), (0, 0, 1, 0),
])
def test_summary_and_impact_normal_validation_remains_strict(normal):
    with pytest.raises(ValueError, match="summary first_normal_a_to_b"):
        _summary(first_normal_a_to_b=normal)
    with pytest.raises(ValueError, match="impact normal_a_to_b"):
        _impact(normal_a_to_b=normal)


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
    with pytest.raises(ValueError, match="unclaimed|occupancy count"):
        load_automatic_contacts(path)


def test_duplicate_pair_summaries_are_rejected(tmp_path):
    path = _save(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_summaries"] = np.repeat(arrays["pair_summaries"], 2, axis=0)
    manifest["row_counts"]["pair_summaries"] = 2
    manifest["batches"][0]["pair_summary_count"] = 2
    manifest["batches"][0]["pair_summary_occupancy"] = [7, 7]
    _write(path, manifest, arrays)
    with pytest.raises(ValueError, match="duplicate|occupancy count"):
        load_automatic_contacts(path)


def test_impact_peak_force_must_match_joined_substep_duration(tmp_path):
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_impact_runs"][0, 16] = 12.9
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="peak normal force"):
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


def test_v6_requires_pair_summary_array(tmp_path):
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
    {"impact_peak_force_n": 0.0},
    {"macro_separation_s": 0.0},
    {"friction_slip_epsilon_m_s": -0.1},
    {"graph_rotation_drift_deg": 0.0},
    {"graph_normal_drift_deg": -1.0},
    {"graph_position_drift_m": 0.0},
    {"derive_geometry_limits": "yes"},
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
        last_occupied_substep=-1, longest_absent_substeps=4,
        occupancy_packed_bits=0)
    assert summary.occupied_substeps == 0


@pytest.mark.parametrize("capacity", [0, -1, True, 1.5])
def test_automatic_contact_cfg_rejects_invalid_capacity(capacity):
    values = cfg().__dict__.copy()
    values["summary_capacity"] = capacity
    with pytest.raises(ValueError, match="capacity"):
        AutomaticContactCfg(**values)

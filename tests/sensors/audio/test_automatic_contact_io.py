"""Roundtrip and corruption tests for portable automatic-contact artifacts."""
from __future__ import annotations

from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from tests.sensors.audio.automatic_contact_reader_fixtures import (
    load_automatic_contacts, save_automatic_contacts_v4,
)
from sensetwin.sensors.audio.automatic_contact_model import PairAcousticSummary
from sensetwin.sensors.audio.automatic_contact_world import world_batch
from tests.sensors.audio.automatic_contact_fixtures import (
    batch, contact, pose, support,
)
from tests.sensors.audio.test_automatic_contact_apply import cfg


def _captures():
    return (batch(0), batch(1, (contact(),)), batch(2, (contact(),)))


def _body_label(body):
    labels = {10: "A0", 11: "B0", 12: "A1", 13: "B1"}
    return labels.get(body, "")


def _summary(**changes):
    values = dict(
        world=0, shape0=0, shape1=1, substep_count=4, occupied_substeps=3,
        first_occupied_substep=0, last_occupied_substep=2,
        longest_absent_substeps=1, normal_impulse_ns=0.2,
        tangential_impulse_ns=(0.1, -0.2, 0.3), friction_work_j=0.01,
        slip_distance_m=0.02, first_closing_speed_m_s=1.5,
        first_midpoint_world_m=(1.0, 2.0, 3.0),
        first_normal_a_to_b=(0.0, 0.0, 1.0), occupancy_packed_bits=0b111)
    values.update(changes)
    return PairAcousticSummary(**values)


def _roundtrip(tmp_path, captures):
    path = tmp_path / "contacts.sensetwin"
    save_automatic_contacts_v4(cfg(), captures, path)
    return path, load_automatic_contacts(path)


def test_empty_roundtrip_preserves_cfg_and_array_widths(tmp_path):
    path, artifact = _roundtrip(tmp_path, ())
    assert artifact.batches == ()
    assert artifact.cfg.shape_members == cfg().shape_members
    assert artifact.manifest["first_sample_index"] is None
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz")),
                     allow_pickle=False) as arrays:
            assert arrays["contacts"].shape == (0, 27)
            assert arrays["contact_poses"].shape == (0, 10)
            assert arrays["event_poses"].shape == (0, 10)
            assert arrays["pair_summaries"].shape == (0, 23)
            assert arrays["pair_impact_runs"].shape == (0, 17)


def test_nonempty_roundtrip_materializes_cpu_tuples(tmp_path):
    _, artifact = _roundtrip(tmp_path, _captures())
    restored = artifact.batches[1]
    assert restored.contacts[0].point0_world_m == (0.0, 0.0, 0.0)
    assert isinstance(restored.contacts[0].force_on_body0_world_n, tuple)
    assert restored.event_body_poses[0].body_id == 10
    assert artifact.manifest["policy"].min_duration_s == 0.02
    assert artifact.manifest["first_sample_index"] == 0
    assert artifact.manifest["last_capture_sequence"] == 2
    assert artifact.manifest["time_semantics"]["batch_time"] == "control_end"


def test_pair_summary_roundtrip_preserves_measured_fields(tmp_path):
    original = batch(1, (contact(),))
    original.pair_summaries = (_summary(),)
    path, artifact = _roundtrip(tmp_path, (original,))
    restored = artifact.batches[0]
    assert restored.pair_summaries == (_summary(),)
    assert len(restored.pair_summaries) == 1
    assert artifact.manifest["array_widths"]["pair_summaries"] == 23
    assert artifact.manifest["pair_summary_units"]["normal_impulse_ns"] == (
        "N.s")
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz"))) as arrays:
            assert arrays["pair_summaries"].shape == (1, 23)


def test_summary_capacity_and_new_policy_are_serialized(tmp_path):
    settings = cfg()
    settings.summary_capacity = 1
    settings.impact_closing_speed_m_s = 0.2
    settings.impact_normal_impulse_ns = 0.3
    settings.impact_peak_force_n = 12.0
    settings.macro_separation_s = 0.4
    settings.friction_slip_epsilon_m_s = 0.005
    settings.graph_rotation_drift_deg = 30.0
    settings.graph_normal_drift_deg = 20.0
    settings.graph_position_drift_m = 0.004
    settings.derive_geometry_limits = False
    original = batch(0)
    original.pair_summaries = (_summary(),)
    path = tmp_path / "contacts.sensetwin"
    save_automatic_contacts_v4(settings, (original,), path)
    artifact = load_automatic_contacts(path)
    assert artifact.cfg.summary_capacity == 1
    policy = artifact.manifest["policy"]
    assert policy.impact_closing_speed_m_s == 0.2
    assert policy.impact_normal_impulse_ns == 0.3
    assert policy.impact_peak_force_n == 12.0
    assert policy.macro_separation_s == 0.4
    assert policy.friction_slip_epsilon_m_s == 0.005
    assert policy.graph_rotation_drift_deg == 30.0
    assert policy.graph_normal_drift_deg == 20.0
    assert policy.graph_position_drift_m == 0.004
    assert policy.derive_geometry_limits is False
    restored = artifact.cfg.runtime_policy()
    assert restored.graph_rotation_drift_deg == 30.0
    assert restored.graph_normal_drift_deg == 20.0
    assert restored.graph_position_drift_m == 0.004
    assert restored.derive_geometry_limits is False
    original.pair_summaries = (_summary(), _summary(shape0=1, shape1=2))
    with pytest.raises(ValueError, match="capacity"):
        save_automatic_contacts_v4(settings, (original,), path)


def test_new_capture_geometry_policy_roundtrips_as_enabled(tmp_path):
    settings = cfg()
    assert settings.derive_geometry_limits is True
    path = tmp_path / "contacts.sensetwin"
    save_automatic_contacts_v4(settings, (batch(0),), path)
    artifact = load_automatic_contacts(path)
    assert artifact.manifest["policy"].derive_geometry_limits is True
    assert artifact.cfg.runtime_policy().derive_geometry_limits is True


def test_legacy_policy_values_default_to_disabled_geometry_derivation():
    from sensetwin.sensors.audio.automatic_contact_io_manifest import (
        policy_from_values,
    )

    policy = policy_from_values({"values": {}, "group_frame": None})
    assert policy.derive_geometry_limits is False


def test_world_batch_filters_and_preserves_pair_summaries(tmp_path):
    original = batch(0)
    original.shape_world = {0: 0, 1: 0, 2: 1, 3: 1}
    original.pair_summaries = (
        _summary(), _summary(world=1, shape0=2, shape1=3))
    _, artifact = _roundtrip(tmp_path, (original,))
    selected = world_batch(artifact.batches[0], 1)
    assert selected.pair_summaries == (
        _summary(world=1, shape0=2, shape1=3),)


def test_negative_one_and_missing_capture_information_survive(tmp_path):
    captures = _captures()[:2] + (batch(4, (contact(),)),)
    _, artifact = _roundtrip(tmp_path, captures)
    assert artifact.batches[0].contact_body_poses[-1].body_id == -1
    assert artifact.manifest["missing"]["capture_gaps"]
    assert artifact.manifest["first_sample_index"] == 0
    assert artifact.manifest["last_sample_index"] == 4


def test_tuple_identity_maps_and_mixed_world_roundtrip(tmp_path):
    original = batch(0)
    second = SimpleNamespace(**{**contact(shape0=2, shape1=3, body0=12,
                                          body1=13).__dict__, "world": 1})
    body_labels = tuple(_body_label(body) for body in range(14))
    body_world = tuple(1 if body in (12, 13) else 0 for body in range(14))
    poses = tuple(SimpleNamespace(world=world, body_id=body,
                                  position_world_m=(0, 0, 0),
                                  quaternion_world_xyzw=(0, 0, 0, 1))
                  for body, world in ((10, 0), (11, 0), (12, 1), (13, 1)))
    captures = (SimpleNamespace(
        **{**original.__dict__, "contacts": (contact(), second),
           "shape_labels": ("A0.shape", "B0.shape", "A1.shape", "B1.shape"),
           "body_labels": body_labels, "shape_body": (10, 11, 12, 13),
           "shape_world": (0, 0, 1, 1), "body_world": body_world,
           "contact_body_poses": poses, "event_body_poses": poses}),)
    _, artifact = _roundtrip(tmp_path, captures)
    restored = artifact.batches[0]
    assert not hasattr(restored, "world")
    assert [sample.world for sample in restored.contacts] == [0, 1]
    assert [pose.world for pose in restored.event_body_poses] == [0, 0, 1, 1]
    assert restored.shape_body == {0: 10, 1: 11, 2: 12, 3: 13}
    assert restored.body_labels[10] == "A0"


def test_dynamic_contact_with_global_static_shape_roundtrip(tmp_path):
    original = batch(0, (support(),))
    capture = SimpleNamespace(
        **{**original.__dict__, "shape_world": {0: 0, 1: 0, 2: -1, 3: 0},
           "body_world": {10: 0, 11: 0, -1: -1}})
    _, artifact = _roundtrip(tmp_path, (capture,))
    restored = artifact.batches[0]
    sample = restored.contacts[0]
    assert sample.world == 0
    assert sample.body1 == -1
    assert restored.shape_world[2] == -1


def test_capture_sequence_jump_is_not_a_missing_capture(tmp_path):
    captures = (batch(0), batch(1, sequence=7))
    _, artifact = _roundtrip(tmp_path, captures)
    assert artifact.manifest["missing"]["capture_gaps"] == []


def _rewrite(path, *, manifest=None, array=None, value=None):
    with ZipFile(path) as archive:
        content = {name: archive.read(name) for name in archive.namelist()}
    if manifest is not None:
        content["manifest.json"] = json.dumps(manifest).encode()
    if array is not None:
        content["arrays.npz"] = _rewritten_array(
            content["arrays.npz"], array, value)
    _write_archive(path, content)


def _write_archive(path, content):
    with ZipFile(path, "w") as archive:
        for name, payload in content.items():
            archive.writestr(name, payload)


def _rewritten_array(payload, name, value):
    with np.load(BytesIO(payload), allow_pickle=False) as old:
        arrays = {key: old[key] for key in old.files}
    arrays[name] = value
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


@pytest.mark.parametrize("version", [0, 3, None])
def test_invalid_schema_is_rejected(tmp_path, version):
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["schema_version"] = version
    _rewrite(path, manifest=manifest)
    with pytest.raises(ValueError, match="schema"):
        load_automatic_contacts(path)


@pytest.mark.parametrize("name", ["contacts", "contact_poses", "event_poses",
                                  "pair_summaries"])
def test_nonfinite_arrays_are_rejected(tmp_path, name):
    path, _ = _roundtrip(tmp_path, _captures())
    width = {"contacts": 27, "pair_summaries": 23}.get(name, 10)
    value = np.zeros((1, width))
    value[0, -1] = np.nan
    _rewrite(path, array=name, value=value)
    with pytest.raises(ValueError, match="finite"):
        load_automatic_contacts(path)


def test_non_unit_quaternion_is_rejected(tmp_path):
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz"))) as arrays:
            value = arrays["event_poses"].copy()
    value[0, -1] = 2.0
    _rewrite(path, array="event_poses", value=value)
    with pytest.raises(ValueError, match="quaternion"):
        load_automatic_contacts(path)


def test_bad_map_length_and_index_bounds_are_rejected(tmp_path):
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["batches"][1]["shape_body"].pop("0")
    _rewrite(path, manifest=manifest)
    with pytest.raises(ValueError, match="map length"):
        load_automatic_contacts(path)
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz"))) as arrays:
            value = arrays["contacts"].copy()
    value[0, 5] = 99
    _rewrite(path, array="contacts", value=value)
    with pytest.raises(ValueError, match="out of bounds"):
        load_automatic_contacts(path)


def test_contact_world_must_match_identity_maps(tmp_path):
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz"))) as arrays:
            value = arrays["contacts"].copy()
    value[0, 4] = 1
    _rewrite(path, array="contacts", value=value)
    with pytest.raises(ValueError, match="world"):
        load_automatic_contacts(path)


def test_sample_order_is_validated(tmp_path):
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["batches"][1]["sample_index"] = 0
    _rewrite(path, manifest=manifest)
    with pytest.raises(ValueError, match="unclaimed|out of order"):
        load_automatic_contacts(path)

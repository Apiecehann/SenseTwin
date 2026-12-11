"""Roundtrip and corruption tests for portable automatic-contact artifacts."""
from __future__ import annotations

from io import BytesIO
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from sensetwin.envs.automatic_contact_cfg import AutomaticContactCfg
from sensetwin.sensors.audio.automatic_contact_io import (
    load_automatic_contacts, save_automatic_contacts,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    batch, contact, pose, support,
)
from tests.sensors.audio.test_automatic_contact_apply import cfg


def _captures():
    return (batch(0), batch(1, (contact(),)), batch(2, (contact(),)))


def _roundtrip(tmp_path, captures):
    path = tmp_path / "contacts.sensetwin"
    save_automatic_contacts(cfg(), captures, path)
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
    body_labels = tuple("A0" if body == 10 else "B0" if body == 11
                        else "A1" if body == 12 else "B1" if body == 13
                        else "" for body in range(14))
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
        with np.load(BytesIO(content["arrays.npz"]), allow_pickle=False) as old:
            arrays = {name: old[name] for name in old.files}
        arrays[array] = value
        stream = BytesIO()
        np.savez_compressed(stream, **arrays)
        content["arrays.npz"] = stream.getvalue()
    with ZipFile(path, "w") as archive:
        for name, payload in content.items():
            archive.writestr(name, payload)


@pytest.mark.parametrize("version", [0, 2, None])
def test_invalid_schema_is_rejected(tmp_path, version):
    path, _ = _roundtrip(tmp_path, _captures())
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["schema_version"] = version
    _rewrite(path, manifest=manifest)
    with pytest.raises(ValueError, match="schema"):
        load_automatic_contacts(path)


@pytest.mark.parametrize("name", ["contacts", "contact_poses", "event_poses"])
def test_nonfinite_arrays_are_rejected(tmp_path, name):
    path, _ = _roundtrip(tmp_path, _captures())
    width = 27 if name == "contacts" else 10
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

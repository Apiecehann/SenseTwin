"""Schema-v4 model, IO, runtime, and evidence-propagation contracts."""
from __future__ import annotations

from dataclasses import dataclass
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
from sensetwin.sensors.audio.automatic_contact_io_schema import (
    PAIR_IMPACT_RUN_UNITS, SCHEMA_VERSION, WIDTHS,
    V4_PAIR_IMPACT_RUN_UNITS,
)
from sensetwin.sensors.audio.automatic_contact_model import (
    PairAcousticSummary, PairImpactRun,
)
from sensetwin.sensors.audio.automatic_contact_ports import pose_source
from sensetwin.sensors.audio.automatic_contact_runtime import (
    AutomaticContactRuntime,
)
from sensetwin.sensors.audio.automatic_contact_world import world_batch
from tests.sensors.audio.automatic_contact_fixtures import DT, batch, contact
from tests.sensors.audio.test_automatic_contact_apply import cfg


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


def _impact(**changes):
    values = dict(
        sample_index=0, world=0, shape0=0, shape1=1,
        first_positive_substep=0, first_positive_normal_impulse_ns=0.1,
        first_positive_closing_speed_m_s=1.5,
        midpoint_world_m=(1.0, 2.0, 3.0), normal_a_to_b=(0.0, 0.0, 1.0),
        peak_substep_normal_impulse_ns=0.2, peak_substep_index=2,
        rise_normal_impulse_ns=0.25,
        peak_normal_force_n=0.2 / (DT / 4))
    values.update(changes)
    return PairImpactRun(**values)


def _capture():
    item = batch(0, (contact(),))
    item.pair_summaries = (_summary(),)
    item.pair_impact_runs = (_impact(),)
    return item


def _roundtrip(tmp_path, captures=None, settings=None):
    path = tmp_path / "v4.sensetwin"
    save_automatic_contacts_v4(settings or cfg(), captures or (_capture(),),
                               path)
    return path, load_automatic_contacts(path)


def _rewrite(path, manifest=None, arrays=None):
    with ZipFile(path) as archive:
        content = {name: archive.read(name) for name in archive.namelist()}
    if manifest is not None:
        content["manifest.json"] = json.dumps(manifest).encode()
    if arrays is not None:
        stream = BytesIO()
        np.savez_compressed(stream, **arrays)
        content["arrays.npz"] = stream.getvalue()
    with ZipFile(path, "w") as archive:
        for name, payload in content.items():
            archive.writestr(name, payload)


def _read(path):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        with np.load(BytesIO(archive.read("arrays.npz"))) as payload:
            arrays = {name: payload[name] for name in payload.files}
    return manifest, arrays


def test_v4_roundtrip_preserves_exact_seventeen_impact_columns(tmp_path):
    path, artifact = _roundtrip(tmp_path)
    restored = artifact.batches[0]
    assert artifact.manifest["schema_version"] == 4
    assert WIDTHS["pair_summaries"] == 23
    assert artifact.manifest["array_widths"]["pair_impact_runs"] == 17
    assert restored.pair_summaries == (_summary(),)
    assert restored.pair_impact_runs == (_impact(),)
    assert artifact.manifest["row_counts"] == {
        "contacts": 1, "contact_poses": len(restored.contact_body_poses),
        "event_poses": len(restored.event_body_poses),
        "pair_summaries": 1, "pair_impact_runs": 1}
    assert artifact.manifest["pair_impact_run_units"] == (
        V4_PAIR_IMPACT_RUN_UNITS)
    assert artifact.manifest["array_keys"]["sequence"] == [
        "contacts", "pair_summaries"]
    with ZipFile(path) as archive:
        with np.load(BytesIO(archive.read("arrays.npz"))) as arrays:
            assert arrays["pair_summaries"].shape == (1, 23)
            assert arrays["pair_impact_runs"].shape == (1, 17)


@pytest.mark.parametrize("version", [1, 2, 3])
def test_v1_to_v3_are_rejected_without_compatibility_maps(tmp_path, version):
    path, _ = _roundtrip(tmp_path)
    manifest, _arrays = _read(path)
    manifest["schema_version"] = version
    _rewrite(path, manifest=manifest)
    with pytest.raises(ValueError, match="schema_version"):
        load_automatic_contacts(path)


def test_v4_requires_both_evidence_arrays_and_exact_row_counts(tmp_path):
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    arrays.pop("pair_impact_runs")
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="missing"):
        load_automatic_contacts(path)
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    manifest["row_counts"]["pair_impact_runs"] = 0
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="row counts"):
        load_automatic_contacts(path)


def test_impact_rows_use_sample_key_not_sequence_width_heuristic(tmp_path):
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_impact_runs"][0, 0] = 99
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="unclaimed"):
        load_automatic_contacts(path)


def test_impact_window_must_be_occupied_in_joined_summary(tmp_path):
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_summaries"][0, 5] = 2
    arrays["pair_summaries"][0, 6] = 1
    arrays["pair_summaries"][0, 7] = 1
    arrays["pair_summaries"][0, 8] = 1
    manifest["batches"][0]["pair_summary_occupancy"] = [0b010]
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="occupied"):
        load_automatic_contacts(path)


def test_run_and_summary_capacities_roundtrip_and_bound_save(tmp_path):
    settings = cfg()
    settings.impact_run_capacity = 1
    item = _capture()
    item.pair_impact_runs = (
        _impact(), _impact(first_positive_substep=3, peak_substep_index=3))
    with pytest.raises(ValueError, match="impact_run_capacity"):
        save_automatic_contacts_v4(settings, (item,), tmp_path / "v4")
    _, artifact = _roundtrip(tmp_path, settings=settings)
    assert artifact.cfg.impact_run_capacity == 1


@pytest.mark.parametrize("changes", [
    {"first_positive_normal_impulse_ns": 0.0},
    {"peak_substep_index": -1},
    {"normal_a_to_b": (0.0, 0.0, 0.0)},
    {"peak_substep_normal_impulse_ns": 0.01},
    {"rise_normal_impulse_ns": 0.0},
    {"rise_normal_impulse_ns": float("nan")},
    {"rise_normal_impulse_ns": 0.01},
    {"peak_normal_force_n": 0.0},
    {"peak_normal_force_n": float("nan")},
])
def test_impact_model_rejects_invalid_measurements(changes):
    with pytest.raises(ValueError):
        _impact(**changes)


def test_audio_impact_rise_impulse_is_mandatory():
    values = vars(_impact())
    values.pop("rise_normal_impulse_ns")
    with pytest.raises(TypeError, match="rise_normal_impulse_ns"):
        PairImpactRun(**values)


def test_width_fifteen_v4_impact_rows_are_rejected(tmp_path):
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_impact_runs"] = arrays["pair_impact_runs"][:, :15]
    manifest["array_widths"]["pair_impact_runs"] = 15
    units = manifest["pair_impact_run_units"]
    units.pop("rise_normal_impulse_ns")
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="array widths"):
        load_automatic_contacts(path)


def test_width_sixteen_v4_impact_rows_are_rejected(tmp_path):
    path, _ = _roundtrip(tmp_path)
    manifest, arrays = _read(path)
    arrays["pair_impact_runs"] = arrays["pair_impact_runs"][:, :16]
    manifest["array_widths"]["pair_impact_runs"] = 16
    units = manifest["pair_impact_run_units"]
    units.pop("peak_normal_force_n")
    _rewrite(path, manifest=manifest, arrays=arrays)
    with pytest.raises(ValueError, match="array widths"):
        load_automatic_contacts(path)


def test_pair_summary_has_no_legacy_impulse_or_compatibility_markers():
    summary = _summary()
    assert not hasattr(summary, "first_contact_normal_impulse_ns")
    assert not hasattr(summary, "compatibility_markers")


def test_runtime_propagates_runs_and_refuses_incomplete_publication():
    @dataclass(frozen=True)
    class Batch:
        sample_index: int = 3
        shape_labels: tuple = ("A0.shape", "B0.shape")
        body_labels: tuple = ("A0", "B0")
        time_s: float = 0.02
        pair_summaries: tuple = ()
        pair_impact_runs: tuple = ()

    class Recorder:
        def read(self, manager, time_s, duration_s):
            return Batch()

        def read_acoustic_summary(self, time_s):
            return SimpleNamespace(
                summaries=(_summary(),),
                impact_runs=(_impact(sample_index=99),),
                overflowed=False, dropped_impact_runs=0,
                dropped_contact_rows=0)

        def reset(self):
            pass

        def close(self):
            pass

    runtime = AutomaticContactRuntime(_runtime_cfg(), Recorder())
    result = runtime.capture(None, 0.02, 0.02)
    assert result.pair_impact_runs == (_impact(sample_index=3),)
    runtime.reset()

    class Incomplete(Recorder):
        def read_acoustic_summary(self, time_s):
            return SimpleNamespace(
                summaries=(), impact_runs=(), overflowed=True,
                dropped_impact_runs=1)

    runtime = AutomaticContactRuntime(_runtime_cfg(), Incomplete())
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        runtime.capture(None, 0.02, 0.02)

    class DroppedRun(Recorder):
        def read_acoustic_summary(self, time_s):
            return SimpleNamespace(
                summaries=(), impact_runs=(), overflowed=False,
                dropped_impact_runs=1, dropped_contact_rows=0)

    runtime = AutomaticContactRuntime(_runtime_cfg(), DroppedRun())
    with pytest.raises(RuntimeError, match="capacity exceeded"):
        runtime.capture(None, 0.02, 0.02)


def _runtime_cfg():
    values = dict(
        shape_members={"A0.shape": "A", "B0.shape": "B"},
        body_members={"A0": "A", "B0": "B"},
        body_to_member={"A": {}, "B": {}})
    return AutomaticContactCfg(**values)


def test_world_and_pose_paths_recognize_impact_only_evidence():
    item = _capture()
    item.pair_summaries = ()
    selected = world_batch(item, 0)
    assert selected.pair_impact_runs == item.pair_impact_runs
    assert world_batch(item, 1).pair_impact_runs == ()
    contact_ids = {item.body_id for item in selected.contact_body_poses}
    assert pose_source(selected, None) == (
        selected.contact_body_poses + tuple(
            item for item in selected.event_body_poses
            if item.body_id not in contact_ids))

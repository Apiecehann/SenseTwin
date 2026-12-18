"""Measured 600 Hz friction consumption without duplicate capture energy."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_acoustics import (
    continuous_friction_sources,
    derive_independent_automatic_contact_acoustics,
)
from sensetwin.sensors.audio.automatic_contact_apply_window import (
    apply_automatic_contact_window,
)
from sensetwin.sensors.audio.automatic_contact_io import (
    open_automatic_contacts, save_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_substep_io import (
    ContactSubstepWriter,
)
from sensetwin.sensors.audio.automatic_contact_substep_replay import (
    SubstepReplayCursor,
)
from sensetwin.sensors.audio.automatic_contact_substep_schema import (
    DTYPES, FIELD_ORDER, WIDTHS,
)
from sensetwin.sim.backends.newton_contact_accumulator_records import (
    PairSubstepForces,
)
from tests.sensors.audio.automatic_contact_fixtures import (
    DT, batch, policy, registry,
)
from tests.sensors.audio.test_automatic_contact_acoustics import (
    capture, summary,
)
from tests.sensors.audio.test_automatic_contact_apply import (
    artifact as load_artifact,
    cfg,
    member,
    observation,
)
from tests.sensors.audio.test_automatic_contact_v5_motion_impacts import Sink
from tests.sensors.audio.test_automatic_contact_v5_stream_apply import (
    ContactReader, ObservationReader,
)


def _summary():
    return replace(summary(impulse=0.02, tangent=(0.2, 0.0, 0.0),
                   work=1.0e-4, slip=0.01, substeps=6, last=5),
                   rolling_work_j=0.0, spin_work_j=0.0,
                   slip_speed_m_s=0.01 / DT, rolling_speed_rad_s=0.0,
                   spin_speed_rad_s=0.0)


def _captures(count=2):
    return tuple(capture(index, _summary()) for index in range(count))


def _arrays(captures, mutate=None):
    return [_capture_arrays(control, mutate) for control in captures]


def _capture_arrays(control, mutate):
    rows = {name: [] for name in FIELD_ORDER}
    for pair in control.pair_summaries:
        _append_pair_rows(rows, control, pair, mutate)
    return _stack_test_rows(rows)


def _append_pair_rows(rows, control, pair, mutate):
    count = pair.substep_count
    dt = control.duration_s / count
    weights = np.where(np.arange(count) % 2, 1.8, 0.2)
    weights /= weights.sum()
    work_weights = weights ** 2 / np.sum(weights ** 2)
    for index, weight in enumerate(weights):
        values = _row(control, pair, index, dt, weight, work_weights[index])
        _append_test_row(rows, values, mutate, control, pair, index)


def _append_test_row(rows, values, mutate, control, pair, index):
    if mutate is not None:
        mutate(values, control, pair, index)
    for name in FIELD_ORDER:
        rows[name].append(values[name])


def _stack_test_rows(rows):
    return {name: np.asarray(
        rows[name], dtype=np.dtype(DTYPES[name])).reshape(
            -1, WIDTHS[name]) if WIDTHS[name] > 1 else np.asarray(
                rows[name], dtype=np.dtype(DTYPES[name]))
        for name in FIELD_ORDER}


def _row(control, pair, index, dt, weight, work_weight):
    return {
        "substep_time_s": control.time_s - control.duration_s
        + (index + 1) * dt,
        "sequence": control.capture_sequence,
        "sample_index": control.sample_index,
        "world": pair.world,
        "shape0": pair.shape0,
        "shape1": pair.shape1,
        "body0": control.shape_body[pair.shape0],
        "body1": control.shape_body[pair.shape1],
        "substep_index": index,
        "normal_impulse_ns": pair.normal_impulse_ns * weight,
        "tangential_impulse_ns": np.asarray(pair.tangential_impulse_ns)
        * weight,
        "friction_work_j": pair.friction_work_j * work_weight,
        "slip_distance_m": pair.slip_distance_m * weight,
        "rolling_work_j": pair.rolling_work_j * work_weight,
        "spin_work_j": pair.spin_work_j * work_weight,
        "slip_speed_m_s": pair.slip_distance_m * weight / dt,
        "rolling_speed_rad_s": pair.rolling_speed_rad_s,
        "spin_speed_rad_s": pair.spin_speed_rad_s,
        "normal_a_to_b": pair.first_normal_a_to_b,
        "midpoint_world_m": pair.first_midpoint_world_m,
    }


def _write_sidecar(path, captures, mutate=None):
    writer = ContactSubstepWriter(path.parent)
    for arrays in _arrays(captures, mutate):
        writer.append(PairSubstepForces(arrays))
    writer.save(path)


def _save_capture(tmp_path, captures, *, required=True):
    settings = cfg()
    settings.capture_substeps = required
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "automatic_contacts.npz"
    save_automatic_contacts(settings, captures, path)
    return path, settings


def _derive(batches, block_size=1):
    return derive_independent_automatic_contact_acoustics(
        (member("A"), member("B")), batches, registry(), policy(),
        motion_initialized=True, return_strikes=True,
        substep_friction_block_size=block_size)


def test_sidecar_replaces_control_friction_and_preserves_impacts(tmp_path):
    captures = _captures()
    path, _ = _save_capture(tmp_path, captures)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    batches = tuple(open_automatic_contacts(path).iter_batches())
    baseline = _derive(captures)
    measured = _derive(batches)
    assert measured.strikes == baseline.strikes
    assert measured.diagnostics["friction_source"] == "contact_substeps_v2"
    assert measured.diagnostics["substep_friction_rows"] == 12
    sources = continuous_friction_sources(measured.friction_sources)
    assert len(sources) == 1
    source = sources[0]
    assert source.n_samples == 12
    assert source.sample_rate_hz == pytest.approx(600.0)
    assert source.provenance == "automatic_substep_measured"
    assert len(np.unique(source.power_w)) == 2
    work = sum(row.power_w * (row.end_s - row.start_s)
               for row in measured.friction_sources)
    assert work == pytest.approx(2.0e-4)
    assert source.power_w.max() / source.power_w.min() > 2.0


def test_existing_sidecar_is_used_even_without_required_capture_flag(tmp_path):
    captures = _captures(1)
    path, _ = _save_capture(tmp_path, captures, required=False)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    measured = _derive(tuple(open_automatic_contacts(path).iter_batches()))
    assert measured.diagnostics["friction_source"] == "contact_substeps_v2"


def test_missing_sidecar_is_explicit_when_required_and_fallback_otherwise(
        tmp_path):
    captures = _captures(1)
    path, _ = _save_capture(tmp_path / "required", captures)
    with pytest.raises(FileNotFoundError, match="sidecar is missing"):
        open_automatic_contacts(path)
    path, _ = _save_capture(tmp_path / "fallback", captures, required=False)
    fallback = _derive(tuple(open_automatic_contacts(path).iter_batches()))
    assert fallback.diagnostics["friction_source"] == "control_pair_summary"
    assert len(fallback.friction_sources) == 1


def test_corrupt_sidecar_never_silently_falls_back(tmp_path):
    captures = _captures(1)
    path, _ = _save_capture(tmp_path, captures, required=False)
    (tmp_path / "contact_substeps.npz").write_bytes(b"not a sidecar")
    with pytest.raises(ValueError, match="invalid contact substep sidecar"):
        open_automatic_contacts(path)


@pytest.mark.parametrize("field,value", (
    ("sequence", 99),
    ("sample_index", 99),
    ("world", 9),
    ("body0", 99),
    ("substep_time_s", 10.0),
))
def test_sidecar_clock_and_identity_misalignment_is_rejected(
        tmp_path, field, value):
    captures = _captures(1)
    path, _ = _save_capture(tmp_path, captures)

    def mutate(row, _control, _pair, index):
        if index == 0:
            row[field] = value

    _write_sidecar(tmp_path / "contact_substeps.npz", captures, mutate)
    with pytest.raises(ValueError):
        tuple(open_automatic_contacts(path).iter_batches())


@pytest.mark.parametrize("sample_index,end_s", ((540, 18.0), (900, 30.0)))
def test_substep_clock_is_exact_for_eighteen_and_thirty_second_captures(
        tmp_path, sample_index, end_s):
    control = SimpleNamespace(
        sample_index=sample_index, capture_sequence=1234,
        time_s=end_s, duration_s=DT, pair_summaries=(_summary(),),
        shape_body={0: 10, 1: 11})
    path = tmp_path / "contact_substeps.npz"
    _write_sidecar(path, (control,))
    with SubstepReplayCursor(path) as cursor:
        arrays = cursor.take(control)
        cursor.finish()
    assert arrays["substep_time_s"][0] == pytest.approx(end_s - DT + DT / 6)
    assert arrays["substep_time_s"][-1] == pytest.approx(end_s)


def test_offline_window_and_source_plan_compile_once_for_high_rate_source(
        tmp_path, monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import friction_plan
    from sensetwin.sensors.audio.pbr_engine.render import friction_source_plan

    source_plan = friction_source_plan.source_plan

    captures = _captures()
    path, _ = _save_capture(tmp_path, captures)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    loaded = load_artifact(tmp_path, captures)
    # The fixture writes a separate artifact; bind the explicit sidecar path.
    result, _ = apply_automatic_contact_window(
        observation((member("A"), member("B"))), loaded,
        substep_path=tmp_path / "contact_substeps.npz")
    source = max(result.friction_sources, key=lambda item: item.n_samples)
    assert sum(item.n_samples for item in result.friction_sources) == 12
    calls = []
    monkeypatch.setattr(friction_plan, "compile_group_plan",
                        lambda *args, **kwargs: calls.append((args, kwargs))
                        or object())
    source_plan(result, source, ())
    assert len(calls) == 1


def test_mixed_sidecar_and_control_friction_is_rejected(tmp_path):
    captures = _captures(2)
    path, _ = _save_capture(tmp_path, captures)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    batches = list(open_automatic_contacts(path).iter_batches())
    batches[1] = replace(batches[1], substep_forces=None)
    with pytest.raises(ValueError, match="cannot mix substep"):
        _derive(batches)


def test_streaming_apply_consumes_attached_sidecar_rows(tmp_path):
    from sensetwin.sensors.audio.automatic_contact_apply import (
        StreamingApplyTransformer,
    )
    from sensetwin.sensors.audio.automatic_contact_stream import ContactWindow

    captures = _captures(4)
    path, _ = _save_capture(tmp_path, captures)
    _write_sidecar(tmp_path / "contact_substeps.npz", captures)
    batches = tuple(open_automatic_contacts(path).iter_batches())
    windows = (
        ContactWindow(0, 2, 0, 2, batches[:3], 0),
        ContactWindow(2, 4, 0, 4, batches[1:], 1),
    )
    events, friction = Sink(), Sink()
    transformer = StreamingApplyTransformer(
        ObservationReader(), ContactReader(windows), events, friction)
    applied = tuple(transformer.iter_windows())
    assert all(item.diagnostics["friction_source"] == "contact_substeps_v2"
               for item in applied)
    rows = tuple(row for chunk in friction.events for row in chunk.rows)
    assert any(row.evidence_source == "automatic_substep_measured"
               for row in rows)

"""Automatic impact-only pairs use object-owned modal energy."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_render import N, _observation, _renderer, native_lib
from test_native_forced import _reference as _forced_reference
import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.contact_record import (
    ContactRecord,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObjectFrame
from sensetwin.sensors.audio.pbr_engine.render import (
    friction_prepared, modal_energy, modal_energy_impacts, spatial,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_source_plan import (
    FrictionRenderError,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyAudit, ModalEnergyError, empty_audit,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    _friction_function,
)


def _measured_observation():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    contact = ContactRecord(
        0.01, "bench.plate.p0", "A.block.p0", (0.0, 0.0, -1.0),
        impulse_ns=0.01, duration_s=0.01, peak_force_n=1.0,
        source="automatic",
    )
    event = DiscreteStrikeEvent(0.01, 0.001, contact=contact)
    return replace(
        _observation(()), group_objects=objects, group_auto_measured=True,
        group_object_frames=(GroupObjectFrame(0.01, objects),),
        events=(event,),
    )


def _with_microphones(obs):
    specs = tuple(
        MicrophoneSpec(f"mic_{index}", MicrophonePose((distance, 0.0, 0.0)))
        for index, distance in enumerate((1.0, 2.0)))
    poses = tuple(spec.pose for spec in specs)
    frames = (MicrophoneFrame(0.0, poses),
              MicrophoneFrame(obs.duration_s, poses))
    return replace(obs, microphones=specs, microphone_frames=frames)


def _forbidden(*_args, **_kwargs):
    raise AssertionError("impact-only automatic render used legacy friction")


def _reference_drive(impact, bank):
    spans = []
    for event, contact in enumerate(impact.impact.contacts):
        active = np.flatnonzero(impact.pulses[event])
        assert len(active)
        onset = int(np.floor(float(contact.time_s) * SR))
        spans.append((onset + active[0], onset + active[-1] + 1,
                      event, active[0], active[-1] + 1))
    assert spans
    first = min(span[0] for span in spans)
    last = max(span[1] for span in spans)
    tail = int(np.ceil(2.0 * np.max(bank.rt60_s, initial=0.0) * SR))
    drive = np.zeros((len(bank.frequency_hz), last - first + tail))
    for start, stop, event, left, right in spans:
        local = impact.pulses[event, left:right]
        pickup = bank.per_event_pickup_gains[event]
        drive[:, start - first:stop - first] += (
            pickup[:, None] * local / bank.mass_kg[:, None])
    return drive


def _cpu_modal_audit(bank, drive):
    if not drive.shape[1] or not np.any(drive):
        return empty_audit()
    modes = np.column_stack((
        bank.frequency_hz, bank.rt60_s, bank.mass_kg,
        bank.radiation_gain.real,
    ))
    count = len(bank.frequency_hz)
    zeros = np.zeros(count)
    _audio, outputs = _forced_reference(
        modes, bank.radiation_gain.imag, zeros, zeros,
        bank.radiation_resistance, drive)
    return ModalEnergyAudit(
        vibration=float(outputs["energy"][-1]),
        input_work=float(outputs["work"][-1]),
        radiated=float(outputs["radiated"][-1]),
        loss=float(outputs["loss"][-1]),
        max_residual=float(np.max(np.abs(outputs["residual"]))),
        max_vibration=float(np.max(outputs["energy"])),
        max_work=float(np.max(outputs["work"])),
        max_radiated=float(np.max(outputs["radiated"])),
        max_loss=float(np.max(outputs["loss"])),
        samples=drive.shape[1],
    )


def _assert_impact_metadata_matches_reference(renderer, impact, actual):
    assert len(impact.banks) == 1
    owners = friction_prepared._owner_map((), (impact,))
    rows = modal_energy_impacts._direct_audits_many(
        renderer, (impact,), impact.n, owners, None)
    owner = rows[0][2] if rows else owners.current_label(tuple(
        member.id for member in impact.plan.groups[0].group.members))
    direct = rows[0][3] if rows else empty_audit()
    bank = impact.banks[0]
    modal = modal_energy.audit_bank(
        renderer, bank, _reference_drive(impact, bank))
    expected = direct + modal
    assert actual == {owner: pytest.approx(expected.metadata())}


def _assert_render_metadata_matches_reference(renderer, metadata):
    plan = prepare_source_plan(renderer, _measured_observation())
    try:
        _assert_impact_metadata_matches_reference(
            renderer, plan.prepared.impacts[0], metadata["modal_energy"])
    finally:
        plan.close()


def test_impact_only_automatic_plan_owns_modal_energy(native_lib, monkeypatch):
    monkeypatch.setattr(friction_prepared, "_plans", _forbidden)
    renderer = _renderer(native_lib)
    plan = prepare_source_plan(renderer, _measured_observation())
    try:
        assert plan.object_energy is True
        assert plan.prepared.sources == ()
        assert len(plan.prepared.impacts) == 1
        impact = plan.prepared.impacts[0]
        assert impact.forced is True and impact.direct is True
        metadata = plan.reference_metadata()
        assert metadata["friction_sources"] == 0
        assert metadata["modal_energy"]
        assert metadata["impact_direct"]
        assert "pressure_budget" not in metadata
        _assert_impact_metadata_matches_reference(
            renderer, impact, metadata["modal_energy"])
    finally:
        plan.close()


@pytest.mark.parametrize("events", [(), (SimpleNamespace(contact=None),)])
def test_nonmeasured_automatic_events_keep_legacy_mono_dispatch(events):
    renderer = SimpleNamespace(_render_friction_impact=object())
    obs = SimpleNamespace(
        friction_sources=(), group_auto_measured=True, events=events)
    assert _friction_function(renderer, obs) is None


@pytest.mark.parametrize("field", (
    "group_holds", "group_loads", "group_preloads",
    "group_supports", "group_support_preloads",
))
def test_sustained_group_evidence_keeps_legacy_mono_dispatch(field):
    renderer = SimpleNamespace(_render_friction_impact=object())
    obs = replace(_measured_observation(), **{field: (object(),)})
    assert _friction_function(renderer, obs) is None


def test_automatic_hold_with_measured_event_uses_legacy_group_render():
    hold = ContactRecord.sustained(
        0.0, 0.1, 1.0, port_a="bench.plate.p0",
        port_b="A.block.p0", normal=(0.0, 0.0, -1.0), source="automatic")
    preload = MeasuredContactPreload(
        "bench.plate.p0", "A.block.p0", (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, -0.01), (0.0, 0.0, 0.0),
        0.01, 0.0, 0.01, source="automatic")
    obs = replace(
        _measured_observation(), group_holds=(hold,),
        group_preloads=(preload,))
    pcm, metadata = make_renderer().render_stream_window(obs)
    assert pcm.shape == (N,) and np.all(np.isfinite(pcm))
    assert np.any(pcm != 0.0)
    assert metadata["pressure_budget"]["credited_work_j"] > 0.0
    assert "modal_energy" not in metadata


def test_empty_automatic_friction_still_rejects_direct_mode(native_lib):
    with pytest.raises(ModalEnergyError, match="calibrated Pa/N"):
        friction_prepared.prepare_friction_source(
            _renderer(native_lib), _measured_observation(), direct=True)


def test_mixed_automatic_events_reject_instead_of_legacy_render(
        native_lib, monkeypatch):
    monkeypatch.setattr(spatial, "_reference_render", _forbidden)
    measured = _measured_observation()
    obs = replace(measured, events=measured.events + (
        DiscreteStrikeEvent(0.02, 0.001),
    ))
    with pytest.raises(FrictionRenderError, match="measured contacts"):
        spatial.render_spatial_48k(
            _renderer(native_lib), _with_microphones(obs))


def test_impact_only_mono_uses_object_ledger(native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    finalize = renderer._finalize_object_pressure
    finalized = []

    def finalize_object(pressure):
        finalized.append(pressure.shape)
        return finalize(pressure)

    monkeypatch.setattr(renderer, "_finalize_object_pressure", finalize_object)
    monkeypatch.setattr(renderer, "_finalize_pressure", _forbidden)
    monkeypatch.setattr(friction_prepared, "_plans", _forbidden)
    pcm, metadata = renderer.render_stream_window(_measured_observation())

    assert finalized == [(N,)]
    assert pcm.shape == (N,) and pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm)) and np.any(pcm != 0.0)
    assert metadata["modal_energy"]
    assert set(metadata["pressure_budget"]) == {"clipped"}
    _assert_render_metadata_matches_reference(renderer, metadata)


def test_impact_only_spatial_channels_skip_legacy_budget(
        native_lib, monkeypatch):
    renderer = _renderer(native_lib)
    finalize = renderer._finalize_object_pressure
    finalized = []

    def finalize_object(pressure):
        finalized.append(pressure.shape)
        return finalize(pressure)

    monkeypatch.setattr(renderer, "_finalize_object_pressure", finalize_object)
    monkeypatch.setattr(renderer, "_finalize_listener_pcm", _forbidden)
    monkeypatch.setattr(spatial, "_reference_render", _forbidden)
    monkeypatch.setattr(friction_prepared, "_plans", _forbidden)
    obs = _with_microphones(_measured_observation())
    pcm, metadata = spatial.render_spatial_48k(renderer, obs)

    assert finalized == [(N,), (N,)]
    assert pcm.shape == (2, N) and pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm))
    assert np.all(np.any(pcm != 0.0, axis=1))
    assert metadata["microphone_ids"] == ["mic_0", "mic_1"]
    assert metadata["modal_energy"]
    assert "pressure_budget" not in metadata
    for channel in metadata["channels"]:
        assert channel["modal_energy"] == metadata["modal_energy"]
        assert set(channel["pressure_budget"]) == {"clipped"}
        assert channel["pressure_budget"]["clipped"] is False
    _assert_render_metadata_matches_reference(renderer, metadata)


def test_event_drive_normalizes_each_frequency_before_cpu_audit(native_lib):
    bank = SimpleNamespace(
        frequency_hz=np.array([1000.0, 2000.0]),
        rt60_s=np.array([0.2, 0.2]), mass_kg=np.array([2.0, 4.0]),
        radiation_gain=np.array([1.0 + 0.5j, 2.0 - 0.25j]),
        radiation_resistance=np.array([0.1, 0.2]),
        per_event_pickup_gains=np.array([[3.0, 5.0], [7.0, 11.0]]),
    )
    pulses = np.zeros((2, 8))
    pulses[0, 2:5] = [1.0, -2.0, 0.5]
    pulses[1, 2:5] = [0.25, 3.0, -1.0]
    impact = SimpleNamespace(
        pulses=pulses, impact=SimpleNamespace(contacts=(
            SimpleNamespace(time_s=0.0),
            SimpleNamespace(time_s=2.0 / SR),
        )),
    )
    drive = modal_energy_impacts._event_drive(
        bank, impact, {0: (2, 5), 1: (4, 7)})
    expected = np.zeros((2, 5))
    expected[:, :3] += np.array([[3.0], [5.0]]) * pulses[0, 2:5]
    expected[:, 2:5] += np.array([[7.0], [11.0]]) * pulses[1, 2:5]
    expected /= bank.mass_kg[:, None]
    np.testing.assert_array_equal(drive, expected)
    actual = modal_energy.audit_bank(_renderer(native_lib), bank, drive)
    tail = int(np.ceil(2.0 * np.max(bank.rt60_s) * SR))
    reference = _cpu_modal_audit(bank, np.pad(drive, ((0, 0), (0, tail))))
    assert actual.metadata() == pytest.approx(reference.metadata())

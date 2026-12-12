"""Automatic impact-only pairs use object-owned modal energy."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_render import (
    N, _observation, _renderer, native_lib,
)
import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.contact_record import ContactRecord
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObjectFrame
from sensetwin.sensors.audio.pbr_engine.render import friction_prepared, spatial
from sensetwin.sensors.audio.pbr_engine.render.friction_source_plan import (
    FrictionRenderError,
)
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    ModalEnergyError,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    _bind_impact_exports, _friction_function,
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


def test_impact_only_automatic_plan_owns_modal_energy(native_lib, monkeypatch):
    monkeypatch.setattr(friction_prepared, "_plans", _forbidden)
    plan = prepare_source_plan(_renderer(native_lib), _measured_observation())
    try:
        assert plan.object_energy is True
        assert plan.prepared.sources == ()
        assert len(plan.prepared.impacts) == 1
        impact = plan.prepared.impacts[0]
        assert impact.forced is True and impact.direct is True
        metadata = plan.reference_metadata()
        assert metadata["friction_sources"] == 0
        assert metadata["modal_energy"]
        assert "pressure_budget" not in metadata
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
    pcm, metadata = make_renderer().render_mono_48k(obs)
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
    _bind_impact_exports(native_lib)
    renderer = _renderer(native_lib)
    finalize = renderer._finalize_object_pressure
    finalized = []

    def finalize_object(pressure):
        finalized.append(pressure.shape)
        return finalize(pressure)

    monkeypatch.setattr(renderer, "_finalize_object_pressure", finalize_object)
    monkeypatch.setattr(renderer, "_finalize_pressure", _forbidden)
    monkeypatch.setattr(friction_prepared, "_plans", _forbidden)
    pcm, metadata = renderer.render_mono_48k(_measured_observation())

    assert finalized == [(N,)]
    assert pcm.shape == (N,) and pcm.dtype == np.float32
    assert np.all(np.isfinite(pcm)) and np.any(pcm != 0.0)
    assert metadata["modal_energy"]
    assert set(metadata["pressure_budget"]) == {"clipped"}


def test_impact_only_spatial_channels_skip_legacy_budget(
        native_lib, monkeypatch):
    _bind_impact_exports(native_lib)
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

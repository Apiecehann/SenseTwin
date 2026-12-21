"""Streaming impacts retain pressure, modal state and physical energy."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_friction_render import SPEC, _renderer, _source, native_lib
from test_prepared_automatic_pairwise import _measured_observation
from sensetwin.learning.visualization.render_driver import _render_one
from sensetwin.sensors.audio.pbr_engine.physics.group import (
    GroupObject, GroupObjectFrame,
)
from sensetwin.sensors.audio.pbr_engine.render.friction import (
    render_prepared_raw,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_impacts import (
    render_friction_impacts,
)
from sensetwin.sensors.audio.pbr_engine.render.manifest import build_manifest
from sensetwin.sensors.audio.pbr_engine.render.modal_energy import (
    modal_energy_totals,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from sensetwin.sensors.audio.pbr_engine.render.renderer import (
    _empty_energy_totals,
)
from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession
from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
    without_structural_friction,
)


def _renderer_with_stream(lib):
    renderer = _renderer(lib)
    renderer.modal_state = {}
    renderer._stream_energy = _empty_energy_totals()
    return renderer


def _assert_impact_energy(metadata):
    totals = modal_energy_totals(metadata)
    assert totals["input_work_j"] > 0.0
    assert totals["radiated_energy_j"] > 0.0
    assert totals["loss_energy_j"] > 0.0
    assert metadata["impact_input_work_j"] > 0.0
    assert metadata["impact_radiated_energy_j"] > 0.0
    assert metadata["impact_loss_energy_j"] > 0.0
    assert totals["energy_balance_residual_j"] == pytest.approx(
        0.0, abs=1.0e-15)


def test_event_renders_nonzero_impact_pcm_and_energy(native_lib):
    renderer = _renderer_with_stream(native_lib)
    pcm, metadata = renderer.render_stream_window(_measured_observation())
    assert np.any(pcm != 0.0)
    _assert_impact_energy(metadata)
    assert metadata["impact_diagnostics"] == []


@pytest.mark.parametrize("material", ["steel", "hardwood"])
def test_metal_wood_impact_is_audible(native_lib, material):
    from group_cases import block_scene, member

    observed = _measured_observation()
    objects = (observed.group_objects[0], member(
        "A", block_scene(material=material)))
    observed = replace(
        observed, group_objects=objects,
        group_object_frames=(replace(
            observed.group_object_frames[0], objects=objects),))
    pcm, metadata = _renderer_with_stream(
        native_lib).render_stream_window(observed)
    assert np.max(np.abs(pcm)) > 1.0e-5
    _assert_impact_energy(metadata)


def test_impact_render_updates_session_state_checksum(native_lib, tmp_path):
    renderer = _renderer_with_stream(native_lib)
    session = RenderSession(
        renderer, tmp_path / "impact.wav", channels=1)
    session.render_window(_measured_observation(), 0)
    assert session.modal_state
    assert session.state_checksum != hashlib.sha256(b"").hexdigest()
    assert session.checksum() == session.state_checksum


def test_impact_plus_friction_reconstructs_combined_pressure(native_lib):
    renderer = _renderer_with_stream(native_lib)
    impact = _measured_observation()
    objects = tuple(GroupObject(name, SPEC, 1.0) for name in ("A", "B"))
    contact = replace(
        impact.events[0].contact, port_a="A.plate.p0",
        port_b="B.plate.p0")
    event = replace(impact.events[0], contact=contact)
    source = replace(
        _source(), start_s=0.02, end_s=0.04,
        sample_times_s=np.array([0.02, 0.04]))
    observed = replace(
        impact, group_objects=objects,
        group_object_frames=(GroupObjectFrame(0.01, objects),),
        events=(event,), friction_sources=(source,))
    plan = prepare_source_plan(renderer, observed)
    try:
        prepared = plan.prepared
        combined, metadata = prepared.render_raw(renderer, False)
        renderer.modal_state = {}
        friction, _ = render_prepared_raw(renderer, prepared, False)
        renderer.modal_state = {}
        impacts = render_friction_impacts(
            renderer, prepared.impacts, prepared.n_samples)
        np.testing.assert_allclose(combined, friction + impacts,
                                   rtol=1.0e-12, atol=1.0e-14)
        totals = modal_energy_totals(metadata)
        for name in ("input_work_j", "radiated_energy_j", "loss_energy_j",
                     "unradiated_energy_j"):
            assert metadata[f"friction_{name}"] + metadata[
                f"impact_{name}"] == pytest.approx(totals[name])
        _assert_impact_energy(metadata)
    finally:
        plan.close()


def test_stream_energy_accumulates_impact_once(native_lib):
    renderer = _renderer_with_stream(native_lib)
    _pcm, metadata = renderer.render_stream_window(_measured_observation())
    energy = renderer._stream_energy
    assert energy["impact_input_work_j"] == pytest.approx(
        metadata["impact_input_work_j"])
    assert energy["impact_radiated_energy_j"] == pytest.approx(
        metadata["impact_radiated_energy_j"])
    assert energy["impact_loss_energy_j"] == pytest.approx(
        metadata["impact_loss_energy_j"])


def test_session_metrics_make_impact_acceptance_applicable(
        native_lib, tmp_path):
    from scripts.benchmark_sonic_collide_impacts import (
        impact_checks, physical_checks,
    )
    from scripts.benchmark_sonic_collide_impacts import impact_summary

    renderer = _renderer_with_stream(native_lib)
    session = RenderSession(
        renderer, tmp_path / "ledger.wav", channels=1)
    observation = _measured_observation()
    pcm = session.render_window(observation, 0)
    session.metrics.add(pcm, 0, session.checksum(),
                        energy=renderer._stream_energy)
    report = session.metrics.as_dict()
    result = {"metrics": report, "events_summary": {"impact": 1}}
    assert report["impact_clusters"]["count"] == 0
    assert report["impact_clusters"]["prescribed_count"] == 1
    assert physical_checks(result, {})["impact_cluster_caps_ok"]
    row = report["impact_direct"]["A|bench"]
    assert set(row) == {"modal_radiated_j", "modal_reserved_j",
                        "direct_radiated_j", "event_energy_j",
                        "impact_cap_j"}
    assert row["direct_radiated_j"] > 0.0
    assert impact_checks(report, {"impact": 1}) == {
        "impact_radiation_present": True,
        "impact_radiation_cap_ok": True,
        "impact_radiation_state": "applicable"}
    summary = impact_summary(report)
    assert summary["owners"] == 1
    # The measured impulse sets recoil independently of authored work.
    impulse = observation.events[0].contact.impulse_ns
    inverse_mass = sum(1 / obj.mass_kg for obj in observation.group_objects)
    recoil = 0.5 * impulse**2 * inverse_mass
    assert summary["event_energy_j"] == pytest.approx(recoil)
    assert row["impact_cap_j"] == pytest.approx(recoil)
    manifest = build_manifest(session, "input", "apply", "policy", "code",
                              1, 0)
    assert manifest.metrics["impact_direct"] == report["impact_direct"]


def test_statistical_friction_removal_keeps_forced_impact_route(native_lib):
    observed = replace(
        _measured_observation(), friction_sources=(_source(),),
        group_holds=(object(),))
    session = SimpleNamespace(statistical_friction=True)
    stripped = without_structural_friction(session, observed)
    assert stripped.friction_sources == ()
    renderer = _renderer_with_stream(native_lib)
    pcm, metadata = renderer.render_stream_window(stripped)
    assert np.any(pcm != 0.0)
    assert renderer.modal_state
    assert metadata["friction_input_work_j"] == 0.0
    _assert_impact_energy(metadata)


def test_statistical_energy_does_not_erase_impact_totals(native_lib):
    renderer = _renderer_with_stream(native_lib)
    renderer.render_stream_window(_measured_observation())
    impact = {
        name: renderer._stream_energy[name]
        for name in renderer._stream_energy if name.startswith("impact_")}
    statistical = {"impact_allowance_shared": False, "pair_energy": [{
        "R_mod": 0.2, "L_mod": 0.3, "W_unradiated": 0.5,
        "W_allowance": 1.0,
    }]}
    renderer._accumulate_energy(statistical)
    energy = renderer._stream_energy
    for name, value in impact.items():
        assert energy[name] == value
    assert energy["friction_input_work_j"] == 1.0
    assert energy["input_work_j"] == pytest.approx(1.0 + impact[
        "impact_input_work_j"])
    assert energy["radiated_energy_j"] == pytest.approx(
        0.2 + impact["impact_radiated_energy_j"])
    assert energy["loss_energy_j"] == pytest.approx(
        0.3 + impact["impact_loss_energy_j"])
    assert energy["energy_balance_residual_j"] == pytest.approx(0.0)


def test_render_driver_keeps_impact_metrics_with_statistical_friction(
        native_lib, tmp_path):
    renderer = _renderer_with_stream(native_lib)
    session = RenderSession(
        renderer, tmp_path / "driver.wav", channels=1)
    session.statistical_friction = True
    session.friction_mode = "statistical"
    session.contact_event_count = 0
    session.push_onset_count = 0
    observed = replace(
        _measured_observation(), friction_sources=(_source(),),
        group_holds=(object(),))
    window = SimpleNamespace(
        observation=observed, start_sample=0, stop_sample=observed.n_samples,
        pre_roll_start_sample=0, friction_chunks=())

    class Writer:
        def write_window(self, _audio, _start):
            pass

    _render_one(session, Writer(), window)
    assert session.metrics.impact_input_work_j > 0.0
    assert session.metrics.impact_radiated_energy_j > 0.0
    assert session.metrics.impact_loss_energy_j > 0.0
    assert session.metrics.friction_input_work_j == 0.0
    assert session.state_checksum != hashlib.sha256(b"").hexdigest()

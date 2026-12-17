"""Effective-policy and causal PCM contracts for benchmark v6."""
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.benchmark_sonic_collide_events import audit_events
from scripts.benchmark_sonic_collide_metrics import PCMMetrics


def _impact(speed=.2, impulse=.1, force=1.):
    return {"kind": "impact", "time_s": .1, "port_a": "a", "port_b": "b",
            "closing_speed_m_s": speed, "motion_first": True,
            "motion_evidence": {"pre_speed": 0., "post_speed": speed},
            "contact": {"impulse_ns": impulse, "peak_force_n": force}}


def _push(time_s=0.):
    return {"kind": "push_onset", "time_s": time_s,
            "port_a": "a", "port_b": "b"}


def _friction(start_s, power_w):
    return {"kind": "friction", "payload": {"rows": [
        {"start_s": start_s, "end_s": start_s + .1, "power_w": power_w}]}}


def test_impact_policy_threshold_bypass_is_rejected():
    policy = {"impact_closing_speed_m_s": .05,
              "impact_normal_impulse_ns": .01, "impact_peak_force_n": 2.}
    audit = audit_events([_impact(force=1.)], 1., {"a", "b"}, policy)
    assert "impact policy threshold" in audit["errors"]


def test_impact_policy_uses_qualification_evidence():
    policy = {"impact_closing_speed_m_s": .05,
              "impact_normal_impulse_ns": .01, "impact_peak_force_n": 10.}
    event = _impact(speed=.6012129, impulse=.0098730298, force=9.5122414)
    event.update(
        qualification_closing_speed_m_s=.6012129,
        qualification_impulse_ns=.0452853702,
        qualification_peak_force_n=14.3174810,
        closing_speed_source="measured_body_state_precontact")
    audit = audit_events([event], 1., {"a", "b"}, policy)
    assert audit["impact"] == 1 and not audit["errors"]


def test_impact_policy_rejects_subthreshold_qualification_evidence():
    policy = {"impact_closing_speed_m_s": .05,
              "impact_normal_impulse_ns": .01, "impact_peak_force_n": 10.}
    event = _impact(speed=.6, impulse=.02, force=20.)
    event.update(
        qualification_closing_speed_m_s=.6,
        qualification_impulse_ns=.009,
        qualification_peak_force_n=9.5,
        closing_speed_source="measured_body_state_precontact")
    audit = audit_events([event], 1., {"a", "b"}, policy)
    assert audit["error_count"] == 2
    assert audit["errors"] == ["impact policy threshold"] * 2


def test_effective_contact_thresholds_accept_measured_impact():
    policy = {"impact_closing_speed_m_s": .05,
              "impact_normal_impulse_ns": .01, "impact_peak_force_n": .5}
    audit = audit_events([_impact()], 1., {"a", "b"}, policy)
    assert audit["impact"] == 1 and not audit["errors"]
    assert audit["first_event_s"] == .1
    assert audit["first_radiating_event_s"] == .1


def test_push_uses_kind_ports_and_time_without_impact_thresholds():
    policy = {"impact_closing_speed_m_s": .05,
              "impact_normal_impulse_ns": .01, "impact_peak_force_n": 10.}
    audit = audit_events([_push()], 1., {"a", "b"}, policy)
    assert audit["push_onset"] == 1 and audit["impact"] == 0
    assert audit["first_event_s"] == 0.
    assert audit["first_radiating_event_s"] is None
    assert not audit["errors"]


def test_nested_static_push_keeps_payload_ports_without_impact_errors():
    record = {"kind": "event", "name": "automatic_contact.event",
              "time_s": 0., "payload": {**_push(), "source_id": "pair"}}
    audit = audit_events([record], 1., {"a", "b"})
    assert audit["push_onset"] == 1 and not audit["errors"]
    assert audit["first_radiating_event_s"] is None


def test_push_ports_are_checked_against_observation_ports():
    event = {**_push(), "port_b": "missing"}
    audit = audit_events([event], 1., {"a", "b"})
    assert audit["errors"] == ["event port"]


def test_unknown_event_kind_does_not_receive_impact_audits():
    event = {"kind": "event", "name": "automatic_contact.event",
             "time_s": .1, "payload": {"kind": "other",
                                        "port_a": "a", "port_b": "b"}}
    audit = audit_events([event], 1., {"a", "b"}, {
        "impact_closing_speed_m_s": .05})
    assert audit["errors"] == ["event kind"]
    assert audit["impact"] == 0
    assert audit["first_radiating_event_s"] is None


def test_impact_requires_motion_evidence():
    event = _impact()
    event["motion_evidence"] = {}
    audit = audit_events([event], 1., {"a", "b"})
    assert audit["errors"] == ["impact motion evidence"]


def test_positive_friction_supplies_radiating_origin_after_static_push():
    records = [_push(), _friction(0., 0.), _friction(12.6333333333, .2)]
    audit = audit_events(records, 18., {"a", "b"})
    assert audit["first_event_s"] == 0.
    assert audit["first_friction_s"] == 0.
    assert audit["first_radiating_event_s"] == 12.6333333333


def test_impact_origin_overrides_earlier_positive_friction():
    audit = audit_events([_friction(.01, .2), _impact()], 1., {"a", "b"})
    assert audit["first_event_s"] == .01
    assert audit["first_radiating_event_s"] == .1


def test_first_impact_origin_is_retained():
    later = _impact()
    later["time_s"] = .2
    audit = audit_events([_friction(.01, .2), _impact(), later], 1., {"a", "b"})
    assert audit["first_radiating_event_s"] == .1


def test_static_push_without_radiation_does_not_require_pcm_response():
    from scripts.benchmark_sonic_collide_impacts import _causal_ok

    causal = {"event_start_s": None, "pre_event_peak": 0.,
              "response_latency_s": None}
    assert _causal_ok({"impact": 0, "push_onset": 1}, causal)


def test_positive_friction_and_impact_keep_pcm_causality_checks():
    from scripts.benchmark_sonic_collide_impacts import _causal_ok

    causal = {"event_start_s": .1, "pre_event_peak": .2,
              "response_latency_s": None}
    assert not _causal_ok({"impact": 0, "push_onset": 1}, causal)
    assert not _causal_ok({"impact": 1, "push_onset": 0}, causal)
    assert not _causal_ok({"impact": 1, "push_onset": 0},
                          {"event_start_s": None})


def test_render_measurement_uses_radiating_origin_and_scene_ports(
        tmp_path, monkeypatch):
    from scripts import benchmark_sonic_collide_render as render_benchmark
    from sensetwin.learning.visualization import render_driver

    port = SimpleNamespace(id="port")
    element = SimpleNamespace(id="element", ports=[port])
    obj = SimpleNamespace(id="object", spec=SimpleNamespace(
        elements=[element]))
    scene = SimpleNamespace(group_objects=[obj])
    observation = SimpleNamespace(scene=scene)
    manifest = SimpleNamespace(telemetry_root="telemetry",
                               contacts_path="contacts")
    mapping = {"n_samples": 48000, "sample_rate": 48000.,
               "input_hash": "input", "policy_hash": "policy",
               "code_hash": "code", "impact_policy": {}}
    rendered = SimpleNamespace(metrics={}, input_hash="input",
                               policy_hash="policy", code_hash="code")
    measured = {}

    def measure(_path, _duration, event_start_s):
        measured["start"] = event_start_s
        return {"peak": 0.}

    def audit(_root, _mapping, ports, **_kwargs):
        measured["ports"] = ports
        return {"first_event_s": 0.,
                "first_radiating_event_s": 12.6333333333}, {}

    monkeypatch.setattr(render_benchmark, "streaming_renderer",
                        lambda _root: object())
    monkeypatch.setattr(render_driver, "finalize_observation_render",
                        lambda *_args, **_kwargs: rendered)
    monkeypatch.setattr(render_benchmark, "telemetry_audit", audit)
    monkeypatch.setattr(render_benchmark, "measure_wav", measure)
    monkeypatch.setattr(render_benchmark, "artifact_bindings",
                        lambda *_args: {})
    monkeypatch.setattr(render_benchmark, "expected_bindings",
                        lambda *_args: {})
    monkeypatch.setattr(render_benchmark, "bindings_valid",
                        lambda *_args: True)
    render_benchmark.render_and_validate(
        tmp_path, manifest, mapping, tmp_path / "rendered.wav", tmp_path,
        observation, False)
    assert measured["start"] == 12.6333333333
    assert measured["ports"] == {"object.element.port"}
    assert rendered.metrics["first_event_s"] == 0.


def test_reconstructed_contact_policy_uses_effective_thresholds():
    from scripts.benchmark_sonic_collide_events import policy_thresholds

    policy = SimpleNamespace(impact_closing_speed_m_s=.05,
        impact_normal_impulse_ns=.01, impact_peak_force_n=2.)
    audit = audit_events(
        [_impact()], 1., {"a", "b"}, policy_thresholds(policy))
    assert "impact policy threshold" in audit["errors"]


def test_unrelated_pre_contact_noise_and_late_response_are_measured():
    pcm = np.zeros((2, 4800))
    pcm[:, :240] = .2
    metrics = PCMMetrics(2, event_start_s=.1)
    metrics.add(pcm)
    causal = metrics.finish()["causality"]
    assert causal["pre_event_peak"] == .2
    assert causal["response_latency_s"] is None


def test_pcm_causal_response_is_block_invariant():
    pcm = np.zeros((2, 4800))
    pcm[:, 4325:] = .2
    whole = PCMMetrics(2, event_start_s=.09)
    split = PCMMetrics(2, event_start_s=.09)
    whole.add(pcm)
    split.add(pcm[:, :1000])
    split.add(pcm[:, 1000:])
    expected = {"event_start_s": .09, "pre_event_peak": 0.,
                "response_latency_s": pytest.approx(5. / 48000.)}
    assert whole.finish()["causality"] == expected
    assert split.finish()["causality"] == expected

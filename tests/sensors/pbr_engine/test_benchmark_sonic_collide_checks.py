"""Negative physical acceptance and provenance gates for benchmark v6."""
from copy import deepcopy

import pytest

from scripts.benchmark_sonic_collide_checks import acceptance
from scripts.benchmark_sonic_collide_impacts import physical_checks
from scripts.benchmark_sonic_collide_render import provenance_checks
from test_benchmark_sonic_collide import _result


def _v6_result():
    result = _result()
    result["schema"] = "sensetwin.sonic_collide_benchmark.v6"
    result["metrics"].update({
        "input_work_j": 1., "radiated_energy_j": .4,
        "loss_energy_j": .3, "unradiated_energy_j": .3,
        "impact_clusters": {"count": 1, "allowance_j": 1.,
            "modal_work_j": .04, "direct_self_energy_j": .06,
            "total_work_j": .1, "max_utilization": .1, "cap_ok": True},
        "physical_pre_clip_peak": .2, "clipped_sample_fraction": 0.,
        "clipped_energy_fraction": 0.})
    result["wav"].update(peak=.2, causality={"event_start_s": .1,
        "pre_event_peak": 0., "response_latency_s": .001})
    result["geometry_basis"] = "usd_collider_descriptors"
    identity = {"sha256": "same", "working_tree_hash": "tree",
                "files": {"build/native/Release/pbr_principled.dll": "dll"}}
    result["provenance"] = {stage: deepcopy(identity) for stage in (
        "capture", "apply", "render", "acceptance")}
    result["expected_provenance"] = deepcopy(result["provenance"])
    return result


def test_v6_physical_acceptance_passes_complete_evidence():
    report = acceptance(_v6_result(), schema="v6")
    assert report["passed"], report["checks"]
    assert report["policy"] == "v6_physical_acceptance_not_calibration"


@pytest.mark.parametrize("prescribed,ok", [
    (1, True), (0, False), (2, False), (True, False), (1., False),
])
def test_empty_cluster_requires_prescribed_evidence(prescribed, ok):
    result = _v6_result()
    cluster = result["metrics"]["impact_clusters"]
    cluster.update(dict.fromkeys(cluster, 0))
    cluster.update(prescribed_count=prescribed, cap_ok=True)
    assert acceptance(result, schema="v6")["passed"] is ok
    cluster["allowance_j"] = 1.
    assert not acceptance(result, schema="v6")["passed"]


def test_mixed_impacts_still_require_generated_clusters():
    result = _v6_result()
    result["events_summary"]["impact"] = 2
    cluster = result["metrics"]["impact_clusters"]
    cluster["prescribed_count"] = 1
    assert physical_checks(result, result["wav"])["impact_cluster_caps_ok"]
    cluster.update(dict.fromkeys(cluster, 0))
    cluster.update(prescribed_count=1, cap_ok=True)
    check = physical_checks(result, result["wav"])
    assert not check["impact_cluster_caps_ok"]


@pytest.mark.parametrize("field,value", [
    ("input_work_j", -1.), ("radiated_energy_j", float("nan")),
    ("energy_balance_residual_j", 1000.),
    ("impact_clusters", {"count": 0}),
])
def test_negative_energy_and_huge_or_missing_caps_fail(field, value):
    result = _v6_result()
    result["metrics"][field] = value
    assert not acceptance(result, schema="v6")["passed"]


def test_missing_impact_owner_fails_physical_acceptance():
    result = _v6_result()
    result["metrics"]["impact_direct"] = {}
    assert not acceptance(result, schema="v6")["checks"][
        "impact_radiation_present"]


def test_huge_unbalanced_residual_fails_even_when_recomputed():
    result = _v6_result()
    result["metrics"].update(input_work_j=1000., radiated_energy_j=0.,
        loss_energy_j=0., unradiated_energy_j=0.,
        energy_balance_residual_j=1000.)
    assert not acceptance(result, schema="v6")["checks"][
        "energy_component_sum_consistent"]


def test_unrelated_noise_before_contact_fails_causality():
    result = _v6_result()
    result["wav"]["causality"]["pre_event_peak"] = .1
    assert not acceptance(result, schema="v6")["checks"]["causal_pcm_response"]


def test_missing_post_contact_pcm_response_fails_causality():
    result = _v6_result()
    result["wav"]["causality"]["response_latency_s"] = None
    assert not acceptance(result, schema="v6")["checks"]["causal_pcm_response"]


def test_friction_only_contact_still_requires_causal_pcm():
    result = _v6_result()
    result["events_summary"].update(impact=0, push_onset=0)
    result["wav"]["causality"]["pre_event_peak"] = .1
    assert not physical_checks(result, result["wav"])["causal_pcm_response"]


def test_dirty_code_identity_mismatch_fails_provenance():
    result = _v6_result()
    result["expected_provenance"]["render"]["working_tree_hash"] = "changed"
    assert not acceptance(result, schema="v6")["checks"][
        "dirty_working_tree_identity_bound"]


def test_capture_apply_render_acceptance_are_bound_separately():
    result = _v6_result()
    result["expected_provenance"]["capture"]["sha256"] = "other"
    checks = provenance_checks(result)
    assert not checks["capture_code_bound"]
    assert checks["apply_code_bound"] and checks["render_code_bound"]
    assert checks["acceptance_code_bound"]


def test_native_dll_identity_is_required():
    result = _v6_result()
    result["provenance"]["render"]["files"] = {}
    assert not provenance_checks(result)["native_library_bound"]


def test_approximated_geometry_is_excluded_from_physical_realness():
    result = _v6_result()
    result["geometry_basis"] = "usd_collider_descriptors:approximated"
    assert not physical_checks(result, result["wav"])[
        "geometry_physical_realness"]


def test_geometry_note_marker_also_excludes_physical_realness():
    result = _v6_result()
    result["geometry_note"] = "robot usd_collider_descriptors:approximated"
    assert not physical_checks(result, result["wav"])[
        "geometry_physical_realness"]


def test_delivery_peak_allows_one_pcm16_quantization_step():
    result = _v6_result()
    result["wav"]["peak"] = .2 + .5 / 32768.0
    assert physical_checks(result, result["wav"])["delivery_statistics_valid"]
    result["wav"]["peak"] = .2 + 2. / 32768.0
    assert not physical_checks(result, result["wav"])[
        "delivery_statistics_valid"]


def test_v5_reports_remain_readable_as_historical_evidence():
    report = acceptance(_result())
    assert report["passed"]
    assert report["policy"] == "v5_engineering_not_calibration"
    assert "impact_cluster_caps_ok" not in report["checks"]


def test_source_identity_hashes_contents_and_dirty_tree(tmp_path, monkeypatch):
    from sensetwin.sensors.audio import (
        automatic_contact_provenance as provenance,
    )

    source = tmp_path / "scripts/benchmark_sonic_collide_checks.py"
    source.parent.mkdir()
    source.write_text("first", encoding="utf-8")
    native = tmp_path / "build/native/Release/pbr_principled.dll"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"native")
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    monkeypatch.setattr(provenance, "_working_tree_identity",
                        lambda: (True, "dirty-tree"))
    first = provenance.source_identity("acceptance")
    source.write_text("second", encoding="utf-8")
    second = provenance.source_identity("acceptance")
    assert first["dirty"] is True
    assert first["working_tree_hash"] == "dirty-tree"
    assert first["sha256"] != second["sha256"]
    assert first["files"]["build/native/Release/pbr_principled.dll"]

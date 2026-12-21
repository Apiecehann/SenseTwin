"""Physical energy, cluster-cap and final-delivery reducer contracts."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.render.metrics import MetricsReducer


def _energy(**changes):
    energy = {"input_work_j": 1., "radiated_energy_j": .4,
              "loss_energy_j": .3, "unradiated_energy_j": .3,
              "energy_balance_residual_j": 999.}
    energy.update(changes)
    return energy


def test_energy_residual_is_recomputed_not_trusted():
    metrics = MetricsReducer()
    metrics.add(np.zeros((2, 4)), 0, energy=_energy())
    assert metrics.as_dict()["energy_balance_residual_j"] == pytest.approx(0.)


@pytest.mark.parametrize("name", ["input_work_j", "radiated_energy_j",
    "loss_energy_j", "unradiated_energy_j"])
@pytest.mark.parametrize("value", [-1., float("nan"), float("inf")])
def test_negative_or_nonfinite_energy_components_fail(name, value):
    metrics = MetricsReducer()
    if value == -1. and name in ("input_work_j", "unradiated_energy_j"):
        metrics.add(np.zeros((2, 4)), 0, energy=_energy(**{name: value}))
        assert metrics.as_dict()[name] == -1.
        return
    with pytest.raises(ValueError, match="finite/nonnegative"):
        metrics.add(np.zeros((2, 4)), 0, energy=_energy(**{name: value}))


def test_delivery_overload_statistics_are_pre_clip_and_streaming():
    metrics = MetricsReducer()
    audio = np.array([[2., .5], [-3., .25]], dtype=np.float32)
    metrics.add(audio, 0, delivery=audio)
    report = metrics.as_dict()
    assert report["physical_pre_clip_peak"] == 3.
    assert report["clipped_sample_count"] == 2
    assert report["clipped_sample_fraction"] == .5
    expected = (4. + 9.) / (4. + .25 + 9. + .0625)
    assert report["clipped_energy_fraction"] == pytest.approx(expected)
    assert math.isfinite(report["clipped_energy_fraction"])


def test_sub_clip_delivery_amplitude_and_energy_scale_linearly():
    audio = np.array([[.2, -.1], [.1, .05]], dtype=np.float32)
    full = MetricsReducer()
    half = MetricsReducer()
    full.add(audio, 0, delivery=audio)
    half.add(audio * .5, 0, delivery=audio * .5)
    full_report, half_report = full.as_dict(), half.as_dict()
    assert half_report["pre_clip_peak"] == pytest.approx(
        full_report["pre_clip_peak"] * .5)
    assert half.sum_squares == pytest.approx(full.sum_squares * .25)
    assert half_report["clipped_sample_count"] == 0
    assert half_report["clipped_energy_fraction"] == 0.


def test_cluster_cap_evidence_is_aggregated_without_history():
    cluster = {"count": 1, "prescribed_count": 2,
               "allowance_j": 1., "modal_work_j": .2,
               "direct_self_energy_j": .1, "total_work_j": .3,
               "max_utilization": .3, "cap_ok": True}
    metrics = MetricsReducer()
    metrics.add(np.zeros((2, 4)), 0, energy={"impact_clusters": cluster})
    metrics.add(np.zeros((2, 4)), 4, energy={"impact_clusters": cluster})
    report = metrics.as_dict()["impact_clusters"]
    assert report["count"] == 2 and report["cap_ok"]
    assert report["prescribed_count"] == 4
    assert report["total_work_j"] == pytest.approx(.6)
    assert "events" not in report


def test_friction_energy_metadata_preserves_cluster_evidence(monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import (
        friction_impacts, friction_prepared, modal_energy_impacts,
        modal_energy_objects,
    )

    cluster = {"count": 1, "allowance_j": 1., "modal_work_j": .2,
               "direct_self_energy_j": .1, "total_work_j": .3,
               "max_utilization": .3, "cap_ok": True}
    monkeypatch.setattr(friction_impacts, "prepare_friction_impacts",
                        lambda *_args: ())
    monkeypatch.setattr(friction_prepared, "_owner_map", lambda *_args: None)
    monkeypatch.setattr(modal_energy_objects, "prepare_energy_sources",
                        lambda *_args: ((), {}))
    monkeypatch.setattr(modal_energy_impacts, "audit_impacts",
                        lambda *_args: {"modal_energy": {},
                                        "impact_clusters": cluster})
    _sources, _impacts, energy = friction_prepared._prepare_energy(
        None, SimpleNamespace(n_samples=4), ())
    assert energy["impact_clusters"] == cluster

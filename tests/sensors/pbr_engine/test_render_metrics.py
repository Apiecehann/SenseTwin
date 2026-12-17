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
    with pytest.raises(ValueError, match="finite/nonnegative"):
        metrics.add(np.zeros((2, 4)), 0, energy=_energy(**{name: value}))


def test_cluster_cap_evidence_is_aggregated_without_history():
    cluster = {"count": 1, "allowance_j": 1., "modal_work_j": .2,
               "direct_self_energy_j": .1, "total_work_j": .3,
               "max_utilization": .3, "cap_ok": True}
    metrics = MetricsReducer()
    metrics.add(np.zeros((2, 4)), 0, energy={"impact_clusters": cluster})
    metrics.add(np.zeros((2, 4)), 4, energy={"impact_clusters": cluster})
    report = metrics.as_dict()["impact_clusters"]
    assert report["count"] == 2 and report["cap_ok"]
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

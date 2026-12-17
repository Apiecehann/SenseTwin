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

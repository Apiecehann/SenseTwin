"""Credit cannot change the realized pressure or fund later samples."""

from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)


@pytest.mark.parametrize("credit", [0., 1.e-30, 1.e30])
def test_credit_never_controls_pressure(credit):
    wave = np.array([-2., 1.e-16, 0., 3., -4.], dtype=np.float32)
    obs = SimpleNamespace(
        n_samples=len(wave), events=(),
        power_w_48k=np.full(len(wave), credit))
    out, meta = PressureBudgetMixin()._finalize_pressure(wave, obs)
    np.testing.assert_array_equal(out, wave)
    report = meta["pressure_budget"]
    assert not report["clipped"]
    assert report["source_reference_energy_j"] == pytest.approx(
        29 * 4 * np.pi / (AIR_IMPEDANCE * SR))


def test_limiter_is_absent():
    assert not hasattr(PressureBudgetMixin, "_budget_pressure")
    assert not hasattr(PressureBudgetMixin, "_budget_pressure_scaled")

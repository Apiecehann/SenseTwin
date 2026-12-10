"""Contact credit combines continuous power with discrete event energy."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE,
    SR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)


def _observation(power=None, events=()):
    return CausalSceneObservation(
        "group_impact", 4 / SR, 4, 1,
        power_w_48k=(np.zeros(0) if power is None else power),
        events=list(events),
    )


def test_empty_power_is_zero_then_event_energy_is_added():
    event = DiscreteStrikeEvent(1 / SR, 0.01)
    credit = PressureBudgetMixin._contact_credit(_observation(events=[event]))
    expected = np.zeros(4)
    expected[1] = SR * event.energy_j * AIR_IMPEDANCE / (2 * math.pi)
    np.testing.assert_allclose(credit, expected, rtol=1.0e-15)


def test_simultaneous_event_energies_add_at_one_sample():
    events = [
        DiscreteStrikeEvent(1 / SR, 0.01),
        DiscreteStrikeEvent(1 / SR, 0.02),
        DiscreteStrikeEvent(3 / SR, 0.03),
    ]
    credit = PressureBudgetMixin._contact_credit(
        _observation(events=events))
    assert credit[0] == 0.0
    assert credit[1] == pytest.approx(SR * 0.03 * AIR_IMPEDANCE
                                      / (2 * math.pi))
    assert credit[2] == 0.0
    assert credit[3] == pytest.approx(SR * 0.03 * AIR_IMPEDANCE
                                      / (2 * math.pi))


def test_sample_aligned_power_is_clamped_without_mutating_input():
    power = np.array([-1.0, 0.5, 0.0, 2.0])
    original = power.copy()
    event = DiscreteStrikeEvent(2 / SR, 0.01)
    credit = PressureBudgetMixin._contact_credit(
        _observation(power=power, events=[event]))
    expected_power = np.array([0.0, 0.5, 0.01 * SR, 2.0])
    expected = expected_power * AIR_IMPEDANCE / (2 * math.pi)
    np.testing.assert_allclose(credit, expected, rtol=1.0e-15)
    np.testing.assert_array_equal(power, original)


@pytest.mark.parametrize("shape", [(3,), (4, 1), (1, 4)])
def test_nonempty_power_must_be_sample_aligned(shape):
    with pytest.raises(ValueError, match="sample-aligned"):
        PressureBudgetMixin._contact_credit(
            _observation(power=np.zeros(shape)))

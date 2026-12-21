"""Independent emission, carried storage and finite liquid inputs."""

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.render.fluid.mixin import (
    _droplet_arrays,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels.fluid import (
    _falling, surface_bubbles,
)
from sensetwin.sensors.audio.pbr_engine.render.pour_jet import (
    ENERGY, JetStream, MIXING_YIELD,
)
from physical_fixtures import renderer


def _jet(seed):
    jet = JetStream(seed, .031, .11)
    jet.admit(.05, 10., 8., 1.5, .001)
    return jet


@pytest.mark.parametrize("seed", range(4))
def test_individual_losses_and_overlapping_sources(seed):
    jet = _jet(seed)
    wave = jet.render(SR//3)
    audit = jet.audit
    assert audit.arrival_work_j == .001
    assert audit.work_j == pytest.approx(.001*MIXING_YIELD, abs=1.e-25)
    assert audit.opening_j == 0.
    assert audit.radiated_j == pytest.approx(wave @ wave * ENERGY)
    assert audit.radiated_j != audit.individual_j
    assert min(audit.individual_j, audit.dissipated_j, audit.closing_j) > 0
    assert abs(audit.residual_j) < 1.e-12 * audit.work_j
    assert audit.balanced
    jet.render(1000)
    assert jet.audit.opening_j == audit.closing_j
    assert jet.audit.work_j == 0.
    assert abs(jet.audit.residual_j) < 1.e-12 * audit.closing_j


def test_failed_yield_comparison_has_no_feedback():
    actual, control = _jet(42), _jet(42)
    actual.budget = 0.
    for count in (1000, 4000):
        np.testing.assert_array_equal(
            actual.render(count), control.render(count))
        assert actual.audit.exceeds_yield
        assert actual.audit.closing_j == control.audit.closing_j
        assert actual.clusters == control.clusters
        np.testing.assert_array_equal(actual.tails, control.tails)


def test_omitted_audit_preserves_motion_and_emission(monkeypatch):
    actual, control = _jet(61), _jet(61)
    monkeypatch.setattr(actual, "_report", lambda *args: None)
    for count in (161, 1880):
        np.testing.assert_array_equal(
            actual.render(count), control.render(count))
        assert actual.mixing == control.mixing
        assert actual.shear_energy == control.shear_energy
        np.testing.assert_array_equal(actual.tails, control.tails)


def test_first_bubble_cannot_use_a_mean_waiting_time_of_work():
    power = np.ones(SR)
    rate = np.ones(SR)
    signal = surface_bubbles(power, rate, .002, 998., 1., 3, SR)
    at = np.flatnonzero(signal)[0] - 1
    assert 0 < at < SR//4
    assert signal @ signal == pytest.approx(at + 1.)
    power[at+1:] = 1.e4
    np.testing.assert_array_equal(
        signal, surface_bubbles(power, rate, .002, 998., 1., 3, SR))


def test_drips_and_continuous_return_share_lifted_work():
    power = np.zeros(SR)
    power[:SR//3] = .005
    stream, _, drops = _falling(
        power, .04, .003, .01, .1, .0001, SR)
    assert np.any(stream) and np.any(drops)
    assert not stream[:SR//10].any()
    assert not drops[:SR//10].any()
    residual = np.cumsum(power-stream-drops**2) / SR
    assert np.min(residual) >= -1.e-15


def _basin(power, aux, drops=()):
    return CausalSceneObservation(
        "fluid_basin_stir", len(power)/SR, len(power), 5,
        primary_material="clear_water", fluid_submode="shake_pour",
        power_w_48k=power, aux_power_w_48k=aux, droplet_events=drops)


def _voice(**kwargs):
    output = np.zeros(kwargs["n_samples"])
    for time, _, amplitude in kwargs["droplet_events"]:
        output[round(time*SR)] += amplitude
    return output


def test_source_work_and_supplied_marks_are_distinct(renderer, monkeypatch):
    monkeypatch.setattr(renderer, "_call_fluid_c", _voice)
    power = np.full(2400, .025)
    obs = _basin(power, power*2, [(.01, .003, .01)])
    out, metadata = renderer._render_fluid_basin_stir(obs)
    report = metadata["fluid_audit"]
    assert report["primary_work_j"] == pytest.approx(.00125)
    assert report["auxiliary_work_j"] == pytest.approx(.0025)
    assert report["droplet_work_j"] is None
    assert report["droplet_radiated_j"] > 0
    assert report["radiated_j"] == pytest.approx(ENERGY*(out @ out))
    assert report["auxiliary_radiated_j"] > 0.
    assert report["primary_radiated_j"] > 0.


def test_nonfinite_drops_and_power_are_explicit(renderer):
    with pytest.raises(ValueError, match="Non-finite droplet"):
        _droplet_arrays([(.001, .003, np.nan)], 2400)
    obs = _basin(np.zeros(1200), np.full(1200, np.nan))
    with pytest.raises(ValueError, match="power"):
        renderer._render_fluid_basin_stir(obs)

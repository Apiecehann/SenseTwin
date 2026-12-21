"""Realized source work for distributed soft textures, before propagation."""
from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.render.kernels import soft_deform
from sensetwin.sensors.audio.pbr_engine.render.soft_energy import audit_soft


def _obs(mode, material, seed, watts, width=.09, gauge=.002):
    count = 4096
    return CausalSceneObservation(
        "soft_deform_fracture", count / SR, count, seed,
        soft_submode=mode, contact_mu=.35, primary_material=material,
        power_w_48k=np.full(count, watts), events=[],
        specimen_dims_m=(.14, width, gauge))


def _passive(obs, power):
    report = audit_soft(None, obs)
    report.check()
    pressure = report.reference_pa.astype(float)
    spent = pressure**2 * (4 * np.pi) / (AIR_IMPEDANCE * SR)
    assert np.all(np.cumsum(spent) <= np.cumsum(power / SR))
    assert pressure.max() > 0
    assert pressure.min() < 0
    return pressure


@pytest.mark.parametrize("obs", [
    _obs("velcro_rip", "velcro_hook_loop", 4, .00012, gauge=.0002),
    _obs("velcro_rip", "velcro_hook_loop", 19, .000012),
    _obs("velcro_rip", "velcro_hook_loop", 16308, 1.e-6),
    _obs("fabric_fold", "fabric", 16308, 1.e-7, .005, .0001),
])
def test_early_rare_crossing_spends_only_past_work(obs):
    wave = _passive(obs, obs.power_w_48k)
    assert wave[:41].any()


def test_board_crossing_spends_only_its_own_auxiliary_work():
    obs = _obs("slice_board_sweep", "dough_soft", 16307, 0.)
    power = np.full(obs.n_samples, 1.e-6)
    wave = _passive(replace(obs, aux_power_w_48k=power), power)
    assert wave[:5].any()
    work = (wave @ wave) * 4 * np.pi / (AIR_IMPEDANCE * SR)
    assert work == pytest.approx(.004 * power[0] / SR, rel=1e-7, abs=0.)


@pytest.mark.parametrize("mode,material", [
    ("fabric_rub", "fabric"), ("fabric_drape", "fabric"),
    ("yarn_creak", "braided_rope"), ("rope_snap", "braided_rope"),
    ("velcro_rip", "velcro_hook_loop"),
])
def test_crossings_follow_measured_slip(mode, material):
    obs = _obs(mode, material, 4, .00012)
    speed = np.zeros(obs.n_samples)
    assert not audit_soft(None, replace(
        obs, slip_speed_48k=speed)).reference_pa.any()
    speed[1024:] = -.03
    wave = _passive(replace(obs, slip_speed_48k=speed), obs.power_w_48k)
    assert not wave[:1024].any()


@pytest.mark.parametrize("mode,material", [
    ("crisp_fruit_slice", "crisp_produce"),
    ("slice_board_sweep", "dough_soft"), ("dough_roll", "dough_soft"),
    ("open_cell_foam", "open_cell_foam"), ("fabric_fold", "fabric"),
    ("velcro_rip", "velcro_hook_loop"),
])
@pytest.mark.parametrize("seed,watts", [(4, .00012), (19, .000012)])
def test_work_stops_without_changing_any_published_sample(
        mode, material, seed, watts):
    obs = _obs(mode, material, seed, watts)
    power = obs.power_w_48k.copy()
    power[2048:] = 0.
    wave = _passive(obs, obs.power_w_48k)
    quiet = _passive(replace(obs, power_w_48k=power), power)
    np.testing.assert_array_equal(wave[:2048], quiet[:2048])
    assert bool(quiet[2048:].any()) == (mode == "open_cell_foam")


def test_crisp_rupture_and_shear_share_work_on_one_emitter(monkeypatch):
    obs = _obs("crisp_fruit_slice", "crisp_produce", 19, .000012)
    arrivals = np.zeros(obs.n_samples)
    arrivals[100] = -1.e4
    monkeypatch.setattr(
        soft_deform, "asperity_excitation", lambda *args: arrivals)
    captured = []
    compact_wave = soft_deform.compact_wave

    def observe(*streams):
        captured.append(streams)
        return compact_wave(*streams)

    monkeypatch.setattr(soft_deform, "compact_wave", observe)
    _passive(obs, obs.power_w_48k)
    [(shear, rupture)] = captured
    work = obs.power_w_48k / SR
    np.testing.assert_allclose(shear[0]**2, .28**2 * work)
    assert np.flatnonzero(rupture[0]).tolist() == [100]
    expected = -.96 * np.sqrt(work[:101].sum())
    assert rupture[0][100] == pytest.approx(expected, abs=0.)

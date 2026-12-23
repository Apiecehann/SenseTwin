"""One seeded source window, checked before listener interference."""
from dataclasses import replace
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics import radiation_batch
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.render import soft
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.soft_energy import audit_soft
from sensetwin.sensors.audio.pbr_engine.render.soft_modal import BankDrives

from physical_fixtures import renderer


@pytest.fixture(autouse=True)
def _cpu_projection(monkeypatch):
    execute = radiation_batch.execute_window

    def cpu(tasks, **options):
        options["backend"] = "numpy"
        return execute(tasks, **options)

    monkeypatch.setattr(radiation_batch, "execute_window", cpu)


def _obs(mode, material, seed=17):
    count = 4096
    return CausalSceneObservation(
        "soft_deform_fracture", count / SR, count, seed,
        soft_submode=mode, contact_mu=.35, primary_material=material,
        power_w_48k=np.full(count, .012),
        events=[DiscreteStrikeEvent(.01, .001)],
        specimen_dims_m=(.14, .09, .002))


def _audit(renderer, obs):
    render = renderer._render_soft_deform_fracture
    expected, _ = render(obs)
    report = audit_soft(renderer, obs)
    np.testing.assert_array_equal(report.reference_pa, expected)
    np.testing.assert_array_equal(render(obs)[0], expected)
    return report


def _joules(pressure):
    return np.asarray(pressure, float)**2 * 4 * np.pi / (AIR_IMPEDANCE * SR)


@pytest.mark.parametrize("mode,material", [
    ("polymer_crinkle", "thin_polymer_shell"),
    ("wood_cleave", "hardwood"),
    ("wood_fan_snap", "hardwood"),
    ("open_cell_foam", "open_cell_foam"),
    ("adhesive_peel", "adhesive_tape"),
    ("rope_snap", "braided_rope"),
])
def test_single_emitter_keeps_coherent_terms(renderer, mode, material):
    obs = _obs(mode, material)
    report = _audit(renderer, obs)
    row = report.sources["surface"]
    energy = _joules(report.reference_pa).sum()
    assert row.compact_radiation_j == pytest.approx(energy, rel=1e-7, abs=0)
    assert row.empirical_loss_j is None
    assert row.empirical_storage_j is None
    assert row.balance_residual_j is None
    report.check()


def test_paper_draw_stays_within_supply_before_fracture(renderer):
    obs = _obs("paper_tear", "paper")
    report = _audit(renderer, obs)
    row = report.sources["surface"]
    supply = obs.power_w_48k / SR
    supply[480] += .001
    excess = np.cumsum(_joules(report.reference_pa) - supply)
    assert excess[-1] < 0
    assert -supply[:299].sum() < excess[298] < 0
    assert np.all(excess <= 0)
    assert row.first_excess_sample is None
    assert row.max_excess_j == 0
    report.check()


def test_sheet_clamps_final_event_and_applies_plate_share(renderer):
    obs = _obs("adhesive_peel", "adhesive_tape")
    event = DiscreteStrikeEvent((obs.n_samples - .2) / SR, .003)
    obs = replace(obs, events=[event], contact_kd=1e6)
    row = _audit(renderer, obs).sources["surface"]
    assert .003 < row.available_j < .003001


@pytest.mark.parametrize("mode,material", [
    ("paper_tear", "paper"), ("adhesive_peel", "adhesive_tape"),
    ("porcelain_crush", "porcelain"), ("cardboard_score", "cardboard")])
def test_packet_prefixes_survive_seeded_changes(renderer, mode, material):
    pressures = []
    for seed in (0, 3, 8, 17, 19, 31):
        obs = _obs(mode, material, seed)
        report = audit_soft(renderer, obs)
        report.check()
        pressure = report.reference_pa
        assert np.any(pressure)
        pressures.append(pressure.tobytes())
    assert len(set(pressures)) > 1
    _check_prefix(renderer, obs, pressure)


def _check_prefix(renderer, obs, pressure):
    power = obs.power_w_48k.copy()
    power[1024:] *= 9.
    altered = replace(obs, power_w_48k=power,
                      events=[*obs.events, DiscreteStrikeEvent(.03, .002)])
    changed = _audit(renderer, altered)
    changed.check()
    np.testing.assert_array_equal(pressure[:1024], changed.reference_pa[:1024])
    early = replace(obs, n_samples=1024, duration_s=1024 / SR,
                    power_w_48k=power[:1024])
    partial = audit_soft(renderer, early)
    partial.check()
    np.testing.assert_array_equal(pressure[:1024], partial.reference_pa)


def test_board_cannot_borrow_from_stock_or_hide_by_cancellation(
        renderer, monkeypatch):
    obs = _obs("slice_board_sweep", "dough_soft")
    wave = np.zeros(obs.n_samples)
    wave[1] = .1
    monkeypatch.setattr(soft, "deforming_pressure", lambda *a: wave)
    monkeypatch.setattr(soft, "_board_pressure", lambda *a: -wave)
    report = _audit(renderer, obs)
    assert not np.any(report.reference_pa)
    board = report.sources["board"]
    surface = report.sources["surface"]
    assert board.compact_radiation_j == surface.compact_radiation_j > 0
    assert board.available_j == pytest.approx(.001)
    assert surface.first_excess_sample is None
    with pytest.raises(ValueError, match="board exceeds work at sample 1"):
        report.check()


def test_listener_context_and_unused_power_cannot_fund_a_snap(renderer):
    obs = _obs("wood_fan_snap", "hardwood")
    obs.aux_power_w_48k = np.ones(obs.n_samples)
    context = object()
    token = active_listener.set(context)
    try:
        report = audit_soft(renderer, obs)
        assert active_listener.get() is context
    finally:
        active_listener.reset(token)
    assert report.sources["surface"].available_j == .001


def test_impact_has_separate_direct_emission_and_storage(renderer):
    obs = _obs("fabric_fold", "fabric")
    report = _audit(renderer, obs)
    report.check()
    impact = report.sources["impact"]
    assert impact.available_j == .001
    assert impact.compact_radiation_j > 0
    bank = report.banks["fixture"]
    assert bank.input_work_j == impact.modal_work_j > 0
    assert bank.closing_storage_j > 0
    assert bank.radiated_j > 0 and bank.internal_loss_j > 0
    spent = bank.radiated_j + bank.internal_loss_j + bank.closing_storage_j
    assert spent == pytest.approx(bank.input_work_j, rel=1e-10, abs=0.)
    with pytest.raises(ValueError, match="bank balance"):
        replace(bank, max_residual_j=bank.radiated_j).check()
    with pytest.raises(ValueError, match="bank losses"):
        replace(bank, radiated_j=2 * bank.radiated_j).check()


def test_porcelain_rubbing_respects_work_before_and_during_strikes(renderer):
    obs = _obs("porcelain_crush", "porcelain")
    report = _audit(renderer, obs)
    skin, rub, impact = report.sources.values()
    power = .012 * 4096 / SR
    assert skin.available_j + rub.available_j == pytest.approx(power)
    assert impact.available_j == .001
    assert impact.compact_radiation_j > 0
    assert len(report.banks) > 1
    allocations = report.allocations.copy()
    fixture = allocations.pop("fixture")
    released = sum(row.available_j for row in allocations.values())
    assert 0 < released < .0005
    assert fixture.available_j == pytest.approx(released)
    total = sum(bank.input_work_j for bank in report.banks.values())
    assert total == pytest.approx(impact.modal_work_j + rub.modal_work_j)
    assert rub.first_excess_sample is None
    assert rub.max_excess_j < 1.e-18
    free = audit_soft(renderer, replace(obs, events=[]))
    free.check()
    alone = free.sources["rubbing"]
    assert 0 < alone.modal_work_j < alone.available_j
    # The strike reduces the net work drawn from rubbing.
    assert 0 < rub.modal_work_j < alone.modal_work_j
    np.testing.assert_array_equal(
        report.reference_pa[:480], free.reference_pa[:480])
    assert np.any(report.reference_pa[:31])
    report.check()


def _single_mode(resistance):
    return ModalBank(
        np.array([1000.]), np.array([.01]), np.array([2.]), np.array([1.]),
        np.ones((1, 1)), ("test",), np.array([.1]),
        radiation_resistance=resistance)


def test_three_coincident_direct_releases_share_one_wave(renderer):
    base = _obs("porcelain_crush", "porcelain")
    scene = {"piece_0": {"dims_m": (.04, .04, .022)}}
    obs = replace(
        base, scene_bodies=scene, secondary_material="open_cell_foam",
        power_w_48k=np.zeros(base.n_samples))
    one = _audit(renderer, obs)
    three = _audit(renderer, replace(obs, events=obs.events * 3))
    one.check()
    three.check()
    single = one.sources["impact"].compact_radiation_j
    impact = three.sources["impact"]
    assert impact.available_j == .003
    assert single > 0
    assert impact.compact_radiation_j == pytest.approx(3 * single, rel=1.e-12)


def test_fragmentation_excludes_unobserved_parents_before_rng(renderer):
    base = _obs("porcelain_crush", "porcelain")
    obs = replace(base, power_w_48k=np.zeros(base.n_samples))
    earlier = [DiscreteStrikeEvent(-.001, .001)]
    silence = _audit(renderer, replace(obs, events=earlier))
    silence.check()
    assert not np.any(silence.reference_pa)
    assert not silence.allocations
    ordinary = _audit(renderer, obs)
    mixed = _audit(renderer, replace(obs, events=earlier + obs.events))
    np.testing.assert_array_equal(mixed.reference_pa, ordinary.reference_pa)


def test_impulse_storage_and_damping_match_analytic_free_motion():
    gamma = math.log(1000.) / .01
    drives = BankDrives(_single_mode(np.array([gamma])))
    drives.rubbing = np.array([1., 0., 0., 0.])
    report, rub, _ = drives.integrate(4)
    report.check()
    omega = 2 * math.pi * 1000
    t = 4 / SR
    x = math.exp(-gamma * t) * math.sin(omega * t) / omega
    v = math.exp(-gamma * t) * math.cos(omega * t) - gamma * x
    stored = v**2 + (omega**2 + gamma**2) * x**2
    assert report.closing_storage_j == pytest.approx(stored, rel=1e-12)
    assert report.radiated_j == pytest.approx((1 - stored) / 4, rel=1e-12)
    np.testing.assert_array_equal(rub, [1., 0., 0., 0.])


def test_simultaneous_inputs_use_the_same_jump_and_unavailable_split():
    drives = BankDrives(_single_mode(None))
    drives.rubbing = np.array([1., 0.])
    drives.strikes.append((0, np.array([-.25]), np.array([1.])))
    report, rub, impact = drives.integrate(2)
    report.check()
    assert report.radiated_j is report.internal_loss_j is None
    assert report.input_work_j == .75**2
    assert rub[0] == .75
    assert impact[0] == -.25 * .75

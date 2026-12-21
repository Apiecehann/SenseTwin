"""Outgoing wave evidence for each owned friction texture realization."""
import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, SR,
)
from sensetwin.sensors.audio.pbr_engine.render import (
    statistical_friction as sf,
)
from tests.sensors.pbr_engine.test_statistical_friction import (
    OBJECTS, _chunk, _row, _window,
)
from tests.sensors.pbr_engine.test_statistical_friction_arrivals import (
    _listener,
)


def _render(seed, count=12000):
    renderer = sf.StatisticalFrictionRenderer(OBJECTS, seed=seed)
    pcm = np.zeros((count, 1))
    row = _row(end=count / SR)
    renderer.render_chunk(_chunk((row,), stop=count), pcm)
    return pcm[:, 0], renderer.meta


def _pair(meta):
    return meta["energy"]["pair_energy"][0]


def _check_prefixes(pressure, meta):
    pair = _pair(meta)
    emitted = 4 * np.pi * pressure ** 2 / (AIR_IMPEDANCE * SR)
    available = np.arange(1, len(pressure) + 1) * _row().power_w / SR
    assert np.all(np.cumsum(emitted) <= available)
    actual = pytest.approx(np.sum(emitted), rel=1.e-12, abs=0.)
    assert pair["R_tex"] == actual
    assert pair["acoustic_input_j"] == actual
    assert pair["acoustic_mismatch_samples"] == 0
    assert pair["statistical_loss_j"] is None
    assert pair["energy_balance_residual_j"] is None
    assert pair["W_captured"] == pytest.approx(available[-1])
    return pair["R_tex"] / pair["expected_radiation_j"]


def test_each_draw_is_passive_and_the_ensemble_tracks_calibration():
    seeds = np.random.default_rng(13).integers(0, 2 ** 63, 48)
    ratios = [_check_prefixes(*_render(seed)) for seed in seeds]
    assert min(ratios) < 1 < max(ratios)
    assert np.mean(ratios) == pytest.approx(1., abs=.05)


def _stream(seed, listeners):
    renderer = sf.StatisticalFrictionRenderer(
        OBJECTS, seed=seed, listeners=listeners)
    pcm = np.zeros((1024, len(listeners) or 1))
    for first, stop in ((0, 1), (1, 53), (53, 127), (127, 550)):
        row = _row(start=first / SR, end=stop / SR)
        chunk = _chunk((row,), first, stop)
        renderer.render_window(_window(first, stop, first), (chunk,), pcm)
    prior = renderer.meta["energy"]["statistical"]
    renderer.render_window(_window(550, 1024, 550), (), pcm)
    assert renderer.meta["energy"]["statistical"] == prior
    return pcm, renderer.meta


@pytest.mark.parametrize("seed", (0, 837112, 36595175))
def test_partition_and_two_flight_paths_keep_one_acoustic_input(seed):
    source, ledger = _render(seed, 550)
    _check_prefixes(source, ledger)
    split, split_meta = _stream(seed, ())
    np.testing.assert_allclose(split[:550, 0], source, atol=1.e-15)
    _check_prefixes(split[:550, 0], split_meta)
    pcm, observed = _stream(seed, (_listener(1.), _listener(2.)))
    assert np.all(np.any(pcm[550:] != 0., axis=0))
    expected = ledger["energy"]["statistical"]
    actual = observed["energy"]["statistical"]
    assert actual == pytest.approx(expected, rel=1.e-11, abs=0.)
    assert actual["statistical_acoustic_mismatch_samples"] == 0
    measured = sum(a["acoustic_input_j"] for a in observed["audits"])
    assert measured == pytest.approx(
        actual["statistical_acoustic_input_j"], rel=1.e-12, abs=0.)


def test_pressure_permutation_cannot_hide_behind_equal_totals(monkeypatch):
    baseline, original = _render(7, 64)
    generate = sf._source_pressure

    def corrupted(*args):
        pressure = generate(*args)
        pressure[:2] = pressure[1::-1]
        return pressure

    monkeypatch.setattr(sf, "_source_pressure", corrupted)
    received, meta = _render(7, 64)
    np.testing.assert_array_equal(received[:2], baseline[1::-1])
    initial = _pair(original)["acoustic_input_j"]
    assert _pair(meta)["acoustic_input_j"] == initial
    assert _pair(meta)["R_tex"] == pytest.approx(
        _pair(original)["R_tex"], rel=1.e-12, abs=0.)
    assert _pair(meta)["acoustic_mismatch_samples"] == 2
    assert meta["audits"][0]["acoustic_mismatch_samples"] == 2
    totals = meta["energy"]["statistical"]
    assert totals["statistical_acoustic_mismatch_samples"] == 2


def test_corrupted_pressure_does_not_redefine_input(monkeypatch):
    baseline, original = _render(18, 64)
    generate = sf._source_pressure
    monkeypatch.setattr(sf, "_source_pressure", lambda *a: .5 * generate(*a))
    received, meta = _render(18, 64)
    np.testing.assert_array_equal(received, .5 * baseline)
    initial = _pair(original)["acoustic_input_j"]
    assert _pair(meta)["acoustic_input_j"] == initial
    assert _pair(meta)["R_tex"] == .25 * _pair(original)["R_tex"]
    assert _pair(meta)["acoustic_mismatch_samples"] == 64


def test_later_work_cannot_pay_for_an_overdrawn_first_sample(monkeypatch):
    def early_pulse(texture, power, amplitude):
        pressure = np.zeros_like(texture)
        pressure[0] = np.sqrt(2 * power[0] * AIR_IMPEDANCE / (4 * np.pi))
        return pressure

    monkeypatch.setattr(sf, "_source_pressure", early_pulse)
    with pytest.raises(ValueError, match="exceeds captured"):
        _render(0, 64)

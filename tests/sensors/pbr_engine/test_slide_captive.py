from types import SimpleNamespace

import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.render.slide import captive
from sensetwin.sensors.audio.pbr_engine.render.slide.captive import (
    SlideCaptiveMixin,
)


def _observation(n, load_n):
    return CausalSceneObservation(
        "joint_lugre_and_seal", n / SR, n, 11,
        joint_submode="ratchet_pawl", char_length_m=0.1,
        joint_radius_m=0.01, contact_mu=0.5, slip_speed_48k=np.ones(n),
        load_n_48k=np.full(n, load_n), events=[])


def _render(monkeypatch, load_n):
    n = 32
    track = np.resize(np.array([1.0, -0.5, 0.25]), n)
    stock = (None, 0.0, None, 0.1, 0.02, 0.001, 0.01)
    monkeypatch.setattr(captive, "_captive_stock", lambda *args: stock)

    def drive(renderer, obs, journal, wall, bank, lead, radius, work):
        signal = np.sqrt(work / SR) * track
        return signal, signal, np.array([1000.0]), 1.0, bank

    def texture(obs, stock, journal, wall, radius, length, width, gauge,
                drive_signal, transmission):
        return drive_signal * track, 0.5, 1.0

    monkeypatch.setattr(captive, "_captive_drive", drive)
    monkeypatch.setattr(captive, "_captive_texture", texture)
    renderer = object.__new__(SlideCaptiveMixin)
    monkeypatch.setattr(renderer, "_render_modal_impacts",
                        lambda *args: np.zeros(n), raising=False)

    def reject_local_budget(*args):
        raise AssertionError(
            "captive synthesis applied a local pressure budget")

    monkeypatch.setattr(renderer, "_budget_pressure", reject_local_budget,
                        raising=False)
    pcm, _ = renderer._render_captive_slide(
        _observation(n, load_n), SimpleNamespace(), SimpleNamespace())
    return pcm


def test_captive_slide_preserves_linear_pressure_above_old_ceiling(monkeypatch):
    quiet = _render(monkeypatch, 10000.0)
    loud = _render(monkeypatch, 40000.0)
    assert np.max(np.abs(quiet)) > 0.84
    assert np.max(np.abs(loud)) > 1.0
    np.testing.assert_allclose(loud, 2.0 * quiet, rtol=1.e-6)

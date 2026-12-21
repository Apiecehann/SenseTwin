import numpy as np

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
)
from sensetwin.sensors.audio.pbr_engine.render.granular import GranularMixin
from sensetwin.sensors.audio.pbr_engine.render import granular


def _renderer():
    return object.__new__(GranularMixin)


def _observation(n, **changes):
    fields = dict(
        granular_submode="water_plunge",
        primary_material="stone",
        secondary_material="water",
        source_body_material="ceramic",
        events=[],
        droplet_events=[],
        scene_bodies={},
    )
    fields.update(changes)
    return CausalSceneObservation("granular_flow", n / SR, n, 7, **fields)


def _track(n):
    return np.resize(np.array([1.5, -0.75, 0.5]), n)


def _patch_water_tracks(monkeypatch, n, amplitude):
    track = amplitude * _track(n)
    monkeypatch.setattr(granular, "grain_impacts",
                        lambda *args, **kwargs: track)
    monkeypatch.setattr(granular, "event_phases",
                        lambda *args: (np.ones(n),))
    renderer = _renderer()
    monkeypatch.setattr(renderer, "_plunge_fluid",
                        lambda obs, count: track)
    monkeypatch.setattr(renderer, "_water_entry",
                        lambda obs, events, material: track, raising=False)
    return renderer


def test_water_plunge_has_no_pre_delivery_amplitude_saturation(monkeypatch):
    n = 32
    quiet = _patch_water_tracks(monkeypatch, n, 0.1)
    quiet_pcm, _ = quiet._render_water_plunge(_observation(n))
    loud = _patch_water_tracks(monkeypatch, n, 0.4)
    loud_pcm, _ = loud._render_water_plunge(_observation(n))
    assert np.max(np.abs(quiet_pcm)) < 0.95
    assert np.max(np.abs(loud_pcm)) > 0.95
    np.testing.assert_allclose(loud_pcm, 4.0 * quiet_pcm, rtol=1.e-6)


def test_granular_bed_has_no_pre_delivery_amplitude_saturation(monkeypatch):
    n = 32

    def render(amplitude):
        track = amplitude * _track(n)
        monkeypatch.setattr(granular, "render_grains",
                            lambda *args: (track, track, {}))
        renderer = _renderer()
        monkeypatch.setattr(renderer, "_setdown_track",
                            lambda obs, count: (track, 1))
        return renderer._render_granular_bed(
            _observation(n, granular_submode="block_drop",
                         scene_bodies={"grain_contacts": {}},
                         power_w_48k=np.zeros(n)))[0]

    quiet = render(0.1)
    loud = render(0.4)
    assert np.max(np.abs(quiet)) < 0.653
    assert np.max(np.abs(loud)) > 1.7
    np.testing.assert_allclose(loud, 4.0 * quiet, rtol=1.e-6)

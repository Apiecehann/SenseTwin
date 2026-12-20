"""Analytic channel order, energy, budget and legacy listener parity."""
from __future__ import annotations

from types import SimpleNamespace

from audio_metrics import check_delivery

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from sensetwin.sensors.audio.pbr_engine.core.constants import (
    AIR_IMPEDANCE, C_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener, propagate_compact,
    register_source_position,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)
from sensetwin.sensors.audio.pbr_engine.render.spatial import (
    render_spatial_48k,
)


def _pose(x):
    return MicrophonePose((x, 0.0, 0.0))


def _observation(distances, count=480):
    specs = tuple(MicrophoneSpec(name, _pose(distance))
                  for name, distance in zip(("far", "near"), distances))
    poses = tuple(spec.pose for spec in specs)
    frames = (MicrophoneFrame(0.0, poses),
              MicrophoneFrame(count / SR, poses))
    event = SimpleNamespace(time_s=10.0 / SR, energy_j=1.0e-4,
                            position_m=(0.0, 0.0, 0.0))
    return SimpleNamespace(
        n_samples=count, duration_s=count / SR, microphones=specs,
        microphone_frames=frames, events=(event,),
        power_w_48k=np.zeros(count),
    )


class _ImpulseRenderer(PressureBudgetMixin):
    def __init__(self, strength):
        self.strength = strength
        self.seen = []
        self.reference_pcm = None

    def render_stream_window(self, obs):
        context = active_listener.get()
        self.seen.append(context.spec.id if context else "reference")
        source = np.zeros(obs.n_samples)
        source[10] = self.strength
        if context is None:
            pressure, budget = self._finalize_pressure(source, obs)
            self.reference_pcm = pressure
            return pressure, {"channel": self.seen[-1], **budget}
        pressure = propagate_compact(
            source, (0.0, 0.0, 0.0), obs.n_samples)
        return pressure, {"channel": self.seen[-1]}


def _expected_impulse(distance, count, strength):
    delay = distance * SR / C_AIR
    at = int(round(delay))
    expected = np.zeros(count)
    expected[10 + at] = strength / distance
    return expected.astype(np.float32)


def _energy(pcm):
    pressure = pcm.astype(float)
    return float(4.0 * np.pi * np.sum(pressure ** 2) / (AIR_IMPEDANCE * SR))


def test_spatial_channels_follow_declared_order_with_analytic_energy():
    unit_distance = C_AIR * 200.0 / SR
    distances = (2.0 * unit_distance, unit_distance)
    obs = _observation(distances)
    renderer = _ImpulseRenderer(0.01)
    audio, meta = render_spatial_48k(renderer, obs)
    expected = np.stack([_expected_impulse(
        distance, obs.n_samples, renderer.strength) for distance in distances])
    # H2 retarded-time convergence may leave ~1e-18 outside the impulse.
    np.testing.assert_allclose(audio, expected, rtol=0.0, atol=1e-16)
    assert renderer.seen == ["reference", "far", "near"]
    assert meta["microphone_ids"] == ["far", "near"]
    assert [item["channel"] for item in meta["channels"]] == ["far", "near"]
    source_energy = meta["pressure_budget"]["source_reference_energy_j"]
    assert source_energy == pytest.approx(_energy(renderer.reference_pcm))
    assert source_energy != pytest.approx(
        meta["channels"][0]["pressure_budget"]["listener_energy_j"])
    for distance, channel, pcm in zip(distances, meta["channels"], expected):
        budget = channel["pressure_budget"]
        assert budget["listener_energy_j"] == pytest.approx(_energy(pcm))
        credited = obs.events[0].energy_j/distance**2
        assert budget["listener_credit_work_j"] == pytest.approx(credited)
        assert budget["clipped"] is False
    assert _energy(audio[0]) == pytest.approx(_energy(audio[1]) / 4.0)


def test_listener_channels_preserve_geometry_without_credit_limiting():
    unit_distance = C_AIR * 200.0 / SR
    obs = _observation((2.0 * unit_distance, unit_distance))
    # Preserve the historical test impulse of 0.186 Pa at one metre.
    strength = 0.186
    audio, meta = render_spatial_48k(_ImpulseRenderer(strength), obs)
    distances = (2.0 * unit_distance, unit_distance)
    expected = np.stack([_expected_impulse(
        distance, obs.n_samples, strength) for distance in distances])
    np.testing.assert_allclose(audio, expected, rtol=0.0, atol=1.0e-15)
    for pcm, channel in zip(audio, meta["channels"]):
        budget = channel["pressure_budget"]
        assert not budget["clipped"]
        assert _energy(pcm) > 0.0
    assert _energy(audio[0]) < _energy(audio[1])


def test_listener_overload_clips_only_final_delivery(tmp_path):
    unit_distance = C_AIR * 200.0 / SR
    obs = _observation((2.0 * unit_distance, unit_distance))
    audio, meta = render_spatial_48k(_ImpulseRenderer(1.0e6), obs)
    expected = np.stack([
        _expected_impulse(d, obs.n_samples, 1.e6)
        for d in (2 * unit_distance, unit_distance)])
    np.testing.assert_array_equal(audio.max(axis=1), expected.max(axis=1))
    np.testing.assert_array_equal(
        audio.argmax(axis=1), expected.argmax(axis=1))
    assert check_delivery(audio, tmp_path) == 2
    assert np.all(np.isfinite(audio)) and np.max(np.abs(audio)) > 1.0
    for channel in meta["channels"]:
        assert not channel["pressure_budget"]["clipped"]


class _LocalAnchorRenderer(PressureBudgetMixin):
    def render_stream_window(self, obs):
        context = active_listener.get()
        if context is not None:
            register_source_position(context.positions[0])
        return np.full(obs.n_samples, 0.1, dtype=np.float32), {}


def test_source_anchor_budget_registry_is_reset_between_channels():
    obs = _observation((1.0, 2.0))
    obs.events = ()
    obs.power_w_48k = np.ones(obs.n_samples)
    audio, meta = render_spatial_48k(_LocalAnchorRenderer(), obs)
    np.testing.assert_array_equal(audio[0], audio[1])
    energies = [item["pressure_budget"]["listener_energy_j"]
                for item in meta["channels"]]
    assert energies[0] == pytest.approx(energies[1], rel=1.0e-7)


class _LegacyRenderer(PressureBudgetMixin):
    def render_stream_window(self, obs):
        pcm = np.linspace(-0.25, 0.5, obs.n_samples, dtype=np.float32)
        return pcm, {"active": True, "mechanism": "legacy"}

    def _finalize_listener_pcm(self, pcm, obs):
        raise AssertionError("legacy mono entered listener finalization")


def test_no_microphones_preserves_legacy_mono_bitwise_and_metadata():
    obs = SimpleNamespace(n_samples=48, duration_s=0.001, microphones=(),
                          microphone_frames=())
    renderer = _LegacyRenderer()
    expected, expected_meta = renderer.render_stream_window(obs)
    actual, actual_meta = render_spatial_48k(renderer, obs)
    np.testing.assert_array_equal(actual.view(np.uint32),
                                  expected[None, :].view(np.uint32))
    assert actual_meta == {**expected_meta, "microphone_ids": [],
                           "channels": [expected_meta]}
    assert active_listener.get() is None
    assert _registered_sources.get() == ()


def test_no_microphones_ignore_nonidentity_frame_bitwise():
    frame = AcousticFrame((1, 2, 3), ((0, -1, 0), (1, 0, 0), (0, 0, 1)))
    obs = SimpleNamespace(n_samples=48, duration_s=0.001, microphones=(),
                          microphone_frames=(), acoustic_frame=frame)
    renderer = _LegacyRenderer()
    expected, expected_meta = renderer.render_stream_window(obs)
    actual, actual_meta = render_spatial_48k(renderer, obs)
    np.testing.assert_array_equal(actual.view(np.uint32),
                                  expected[None, :].view(np.uint32))
    assert actual_meta == {**expected_meta, "microphone_ids": [],
                           "channels": [expected_meta]}


def test_invalid_registered_anchor_shapes_are_rejected():
    obs = _observation((1.0, 2.0), count=48)

    class _InvalidRenderer(_ImpulseRenderer):
        def render_stream_window(self, obs):
            register_source_position((0.0, 0.0))
            return super().render_stream_window(obs)

    with pytest.raises(ValueError, match="source position"):
        render_spatial_48k(_InvalidRenderer(0.01), obs)
    assert active_listener.get() is None
    assert _registered_sources.get() == ()

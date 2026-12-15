"""Render-boundary world/group covariance without double transforms."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.acoustic_frame import AcousticFrame
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, RHO_AIR, SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    _registered_sources, active_listener, build_listener_track,
    listener_distance_scale, listener_event_arrival, listener_gain,
    propagate_compact, register_source_position,
)
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)
from sensetwin.sensors.audio.pbr_engine.render.spatial import render_spatial_48k

FRAME = AcousticFrame((1.0, 2.0, 3.0),
                      ((0, -1, 0), (1, 0, 0), (0, 0, 1)))
GROUP_MIC = np.asarray((3.43, 0.0, 0.0))
GROUP_EVENT = np.asarray((0.0, 0.0, 0.0))


def _world(point):
    inverse = np.asarray(FRAME.world_to_group_rotation).T
    return FRAME.origin_world_m + inverse @ np.asarray(point)


def _observation(mic, event, frame, count=1024):
    pose = MicrophonePose(tuple(mic))
    frames = (MicrophoneFrame(0.0, (pose,)),
              MicrophoneFrame(count / SR, (pose,)))
    strike = SimpleNamespace(time_s=10.0 / SR, energy_j=1.0e-6,
                             position_m=tuple(event))
    return SimpleNamespace(
        n_samples=count, duration_s=count / SR,
        microphones=(MicrophoneSpec("mic", pose),),
        microphone_frames=frames, events=(strike,),
        power_w_48k=np.zeros(count), acoustic_frame=frame)


def _source(point=(0.1, 0.2, 0.3)):
    point = np.asarray(point, dtype=float)
    aperture = SurfaceAperture(
        point[None, :], np.asarray([1.0]), [(700.0, 1.0)],
        lambda index, values: np.ones(len(values)))
    return AssemblyRadiationSource(
        (aperture,), {}, (np.eye(1),), np.asarray([700.0]),
        (np.zeros(1),), (None,), 1)


def _bank():
    return SimpleNamespace(frequency_hz=np.asarray([700.0]),
                           radiation_source=_source(),
                           radiation_gain=np.asarray([0.25 + 0.1j]))


def _point_gain(point, receiver):
    distance = np.linalg.norm(np.asarray(point) - receiver)
    phase = np.exp(-2j * np.pi * 700.0 * distance / C_AIR)
    return 0.5 * RHO_AIR * 700.0 * phase / distance


class _ModalDirectRenderer(PressureBudgetMixin):
    def __init__(self):
        self.bank = _bank()
        self.observations = []
        self.reference = None

    def render_stream_window(self, obs):
        self.observations.append(obs)
        pulse = np.zeros(obs.n_samples)
        pulse[10] = 1.0e-3
        if active_listener.get() is None:
            pressure = self.bank.radiation_gain[0].real * pulse
            pressure, budget = self._finalize_pressure(pressure, obs)
            self.reference = pressure
            return pressure, {"reference": True, **budget}
        modal = listener_gain(self.bank)[0].real * pulse
        direct = propagate_compact(pulse, GROUP_EVENT, obs.n_samples)
        return GLOBAL_MIC_GAIN * (modal + direct), {}


def _render(obs):
    renderer = _ModalDirectRenderer()
    audio, meta = render_spatial_48k(renderer, obs)
    return renderer, audio[0], meta


def test_nonzero_frame_preserves_modal_direct_and_credit():
    plain = _observation(GROUP_MIC, GROUP_EVENT, None)
    framed = _observation(_world(GROUP_MIC), _world(GROUP_EVENT), FRAME)
    plain.power_w_48k = np.ones(plain.n_samples)
    framed.power_w_48k = np.ones(framed.n_samples)
    base_renderer, baseline, base_meta = _render(plain)
    renderer, actual, meta = _render(framed)
    np.testing.assert_allclose(actual, baseline, rtol=2e-14, atol=1e-18)
    np.testing.assert_array_equal(renderer.reference, base_renderer.reference)
    assert meta["channels"][0]["pressure_budget"] == pytest.approx(
        base_meta["channels"][0]["pressure_budget"])
    distance = np.linalg.norm(GROUP_MIC - GROUP_EVENT)
    arrival = 10 + round(distance * SR / C_AIR)
    retarded = np.arange(len(actual)) - distance * SR / C_AIR
    pulse = np.zeros(len(actual))
    pulse[10] = 1.0e-3
    direct = np.interp(retarded, np.arange(len(actual)), pulse,
                       left=0.0, right=0.0) / distance
    modal = _point_gain((0.1, 0.2, 0.3), GROUP_MIC).real * pulse
    expected = (GLOBAL_MIC_GAIN * (modal + direct)).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-17)
    budget = meta["channels"][0]["pressure_budget"]
    assert budget["listener_credit_work_j"] == pytest.approx(
        (len(actual) / SR + 1.0e-6) / distance**2)


def test_render_transforms_world_events_once_without_mutating_input():
    obs = _observation(_world(GROUP_MIC), _world(GROUP_EVENT), FRAME)
    renderer, _, _ = _render(obs)
    assert obs.events[0].position_m == pytest.approx(_world(GROUP_EVENT))
    assert len(renderer.observations) == 2
    assert all(view is renderer.observations[0]
               for view in renderer.observations)
    assert renderer.observations[0] is not obs
    assert renderer.observations[0].events[0].position_m == pytest.approx(
        GROUP_EVENT)


@contextmanager
def _listening(frame):
    obs = _observation(_world(GROUP_MIC), _world(GROUP_EVENT), frame)
    context = build_listener_track(
        obs.microphones, obs.microphone_frames, obs.n_samples, obs.duration_s,
        acoustic_frame=frame).contexts[0]
    token = active_listener.set(context)
    sources = _registered_sources.set(())
    try:
        yield context
    finally:
        _registered_sources.reset(sources)
        active_listener.reset(token)


def test_group_source_and_anchor_apis_do_not_apply_the_frame_twice():
    source = np.asarray((0.2, -0.1, 0.4))
    count = 1024
    pulse = np.zeros(count)
    pulse[10] = 1.0e-3
    with _listening(FRAME) as context:
        pressure = propagate_compact(pulse, source, count)
        register_source_position(source)
        scale = listener_distance_scale(count)
        arrival = listener_event_arrival(10.0 / SR, source, count)
    distance = np.linalg.norm(context.positions[0] - source)
    retarded = np.arange(count) - distance * SR / C_AIR
    expected = np.interp(retarded, np.arange(count), pulse,
                         left=0.0, right=0.0) / distance
    np.testing.assert_allclose(pressure, expected, rtol=1e-12, atol=1e-18)
    assert np.max(scale) == pytest.approx(1.0 / distance**2)
    assert arrival == 10 + round(distance * SR / C_AIR)


def test_identity_frame_keeps_reference_and_listener_audio_bitwise():
    plain = _observation(GROUP_MIC, GROUP_EVENT, None)
    identity = _observation(GROUP_MIC, GROUP_EVENT, AcousticFrame())
    first_renderer, first, first_meta = _render(plain)
    renderer, second, second_meta = _render(identity)
    np.testing.assert_array_equal(first.view(np.uint32), second.view(np.uint32))
    np.testing.assert_array_equal(first_renderer.reference.view(np.uint32),
                                  renderer.reference.view(np.uint32))
    assert second_meta == first_meta
    assert all(view is identity for view in renderer.observations)

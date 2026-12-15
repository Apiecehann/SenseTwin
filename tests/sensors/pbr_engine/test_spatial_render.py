"""Spatial renderer ordering, native listener selection and legacy parity."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from fixtures import make_renderer, observation
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.microphone import (
    MicrophoneFrame, MicrophonePose, MicrophoneSpec,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.bank import ModalBank
from sensetwin.sensors.audio.pbr_engine.physics.impact import (
    compile_two_body_impact_plan, ImpactEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.bodies import BodyGeometrySpec
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    active_listener, build_listener_track, propagate_compact,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid.pulse import (
    RigidPulseMixin,
)
from sensetwin.sensors.audio.pbr_engine.render.spatial import render_spatial_48k
from sensetwin.sensors.audio.pbr_engine.si_materials import resolve_si_material


def _pose(x):
    return MicrophonePose((x, 0.0, 0.0))


def _context(x=1.0, moving=False):
    n = 480
    spec = MicrophoneSpec("mic")
    end = _pose(2.0 if moving else x)
    frames = (MicrophoneFrame(0.0, (_pose(x),)),
              MicrophoneFrame(0.01, (end,)))
    return build_listener_track((spec,), frames, n, 0.01).contexts[0]


class _GainSource:
    def gain(self, receiver):
        return np.array([1.0 + 0.0j])

    def gain_track(self, receivers, receiver_at, sample_rate):
        return np.array([np.linspace(0.5, 1.5, len(receivers)) + 0.1j])


class _Native(ReferenceSymbol):
    def __init__(self):
        self.strides = []
        self.legacy_calls = 0

    def _reference_impacts_quad(self, *args):
        self.legacy_calls += 1
        return super()._reference_impacts_quad(*args)

    def _reference_impacts_quad_listener(
            self, modes_a, na, quad_a, lr_a, li_a, listener_stride, pickup_a,
            modes_b, nb, quad_b, lr_b, li_b, pickup_b, events, ne, seating,
            sr, audio, force, df, pulses, derivatives, stride, n):
        self.strides.append(listener_stride)
        return super()._reference_impacts_quad_listener(
            modes_a, na, quad_a, lr_a, li_a, listener_stride, pickup_a,
            modes_b, nb, quad_b, lr_b, li_b, pickup_b, events, ne, seating,
            sr, audio, force, df, pulses, derivatives, stride, n)


def _sourced_bank(modes=1):
    bank = ModalBank(np.full(modes, 300.0), np.full(modes, 0.05),
                     np.full(modes, 0.1), np.ones(modes, dtype=complex),
                     np.ones((1, modes)), tuple(str(i) for i in range(modes)),
                     np.full(modes, 0.01))
    object.__setattr__(bank, "radiation_source", _GainSource())
    return bank


def test_modal_impacts_read_static_and_moving_listener_gain_tracks():
    bank = _sourced_bank()
    event = DiscreteStrikeEvent(0.005, 1.0e-4, position_m=(0.0, 0.0, 0.0))
    wood = resolve_si_material("hardwood")
    token = active_listener.set(_context())
    try:
        static = RigidPulseMixin._render_modal_impacts(
            bank, [event], 480, 0.1, wood, wood, include_direct=False)
    finally:
        active_listener.reset(token)
    token = active_listener.set(_context(moving=True))
    try:
        moving = RigidPulseMixin._render_modal_impacts(
            bank, [event], 480, 0.1, wood, wood, include_direct=False)
    finally:
        active_listener.reset(token)
    assert np.max(np.abs(static)) > 0.0
    assert np.max(np.abs(moving)) > 0.0
    assert not np.allclose(static, moving)


def test_native_listener_readout_is_used_only_for_an_active_listener():
    renderer = make_renderer()
    native = _Native()
    renderer.sdt_so = native
    renderer.native_batch = NativeBatch(native)
    wood = resolve_si_material("hardwood")
    geometry = BodyGeometrySpec("hardwood", "solid_block", 0.1,
                                (0.05, 0.05, 0.05))
    plan = compile_two_body_impact_plan(
        wood, wood, geometry, geometry,
        [ImpactEvent(0.01, 0.5, (0.0, 0.0, 0.0), 0.01,
                     position_m=(1.0, 0.0, 0.0))])
    plan = replace(plan, body_a=_sourced_bank(), body_b=_sourced_bank())
    seating = np.ones(480)
    renderer._principled_native(plan, 480, seating)
    assert native.legacy_calls == 1 and native.strides == []
    for moving, stride in ((False, 0), (True, 480)):
        token = active_listener.set(_context(moving=moving))
        try:
            renderer._principled_native(plan, 480, seating)
        finally:
            active_listener.reset(token)
        assert native.strides[-1] == stride
    assert native.legacy_calls == 1


class _OrderedRenderer(PressureBudgetMixin):
    def render_stream_window(self, obs):
        context = active_listener.get()
        strength = np.zeros(obs.n_samples)
        strength[100] = 1.0
        if context is None:
            pressure = GLOBAL_MIC_GAIN*strength
        else:
            pressure = GLOBAL_MIC_GAIN*propagate_compact(
                strength, (0.0, 0.0, 0.0), obs.n_samples)
        name = context.spec.id if context else "reference"
        return pressure, {"channel": name}

    def _finalize_listener_pcm(self, pcm, obs):
        return pcm, {}


def test_spatial_render_preserves_microphone_order_and_shape():
    n = 4800
    specs = (MicrophoneSpec("far", _pose(4.0)),
             MicrophoneSpec("near", _pose(1.0)))
    frames = (MicrophoneFrame(0.0, tuple(spec.pose for spec in specs)),
              MicrophoneFrame(0.1, tuple(spec.pose for spec in specs)))
    obs = CausalSceneObservation("impact", 0.1, n, 1,
                                 microphones=specs, microphone_frames=frames)
    audio, meta = render_spatial_48k(_OrderedRenderer(), obs)
    assert audio.shape == (2, n) and audio.dtype == np.float32
    assert meta["microphone_ids"] == ["far", "near"]
    assert np.max(audio[1]) > np.max(audio[0]) > 0.0


def test_object_energy_spatial_path_skips_budget_reference_and_finalizer(
        monkeypatch):
    from sensetwin.sensors.audio.pbr_engine.render import spatial

    class Plan:
        object_energy = True

        def reference_metadata(self):
            return {"modal_energy": {"A": {"input_work_j": 1.0}}}

        def render(self):
            return np.full(4800, 0.25, dtype=np.float32), {"channel": "object"}

        def close(self):
            pass

    def forbidden(*args, **kwargs):
        raise AssertionError("object energy must not use listener credit")

    monkeypatch.setattr(spatial, "_prepare_source_plan", lambda *args: Plan())
    monkeypatch.setattr(spatial, "_reference_render", forbidden)
    renderer = SimpleNamespace(_finalize_listener_pcm=forbidden)
    spec = MicrophoneSpec("mic", _pose(1.0))
    frames = (MicrophoneFrame(0.0, (spec.pose,)),
              MicrophoneFrame(0.1, (spec.pose,)))
    obs = CausalSceneObservation("impact", 0.1, 4800, 1,
                                 microphones=(spec,), microphone_frames=frames)
    audio, meta = render_spatial_48k(renderer, obs)
    np.testing.assert_array_equal(audio, np.full((1, 4800), 0.25))
    assert meta["modal_energy"]["A"]["input_work_j"] == 1.0


def test_legacy_mono_ignores_microphone_payload_and_is_unchanged():
    obs = observation("wood", [(0.0, 0.0, 0.0)])
    spec = MicrophoneSpec("mic", _pose(1.0))
    frames = (MicrophoneFrame(0.0, (spec.pose,)),
              MicrophoneFrame(obs.duration_s, (spec.pose,)))
    spatial_obs = replace(obs, microphones=(spec,), microphone_frames=frames)
    renderer = make_renderer()
    expected, expected_meta = renderer._render_window_mono(obs)
    actual, actual_meta = renderer._render_window_mono(spatial_obs)
    np.testing.assert_array_equal(actual, expected)
    assert actual_meta == expected_meta


def test_compiled_contact_carries_world_source_without_changing_local_drive():
    wood = resolve_si_material("hardwood")
    geometry = BodyGeometrySpec("hardwood", "solid_block", 0.1,
                                (0.05, 0.05, 0.05))
    plan = compile_two_body_impact_plan(
        wood, wood, geometry, geometry,
        [ImpactEvent(0.01, 0.5, (0.01, 0.0, 0.0), 0.01,
                     point_a=(0.02, 0.0, 0.0),
                     position_m=(3.0, 4.0, 0.0))])
    contact = plan.contacts[0]
    assert contact.position_m == (3.0, 4.0, 0.0)
    assert contact.point_a_m == (0.02, 0.0, 0.0)

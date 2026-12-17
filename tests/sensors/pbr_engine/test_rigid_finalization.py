"""Shared rigid pressure finalization for reference and listener channels."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import SR
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation, DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import active_listener
from sensetwin.sensors.audio.pbr_engine.render.listener import _registered_sources
from sensetwin.sensors.audio.pbr_engine.render.constants import GLOBAL_MIC_GAIN
from sensetwin.sensors.audio.pbr_engine.render.pressure_budget import (
    PressureBudgetMixin,
)
from sensetwin.sensors.audio.pbr_engine.render.rigid import finalize
from sensetwin.sensors.audio.pbr_engine.render.joint import (
    mechanisms, render as joint_render,
)
from sensetwin.sensors.audio.pbr_engine.render.slide import (
    mixin as slide_mixin, spatial as slide_spatial,
)
from sensetwin.sensors.audio.pbr_engine.render.soft import SoftMixin
from sensetwin.sensors.audio.pbr_engine.core.flow import StageFinished


@pytest.fixture(autouse=True)
def _isolated_listener_sources():
    token = _registered_sources.set(())
    try:
        yield
    finally:
        _registered_sources.reset(token)


def test_mono_and_listener_finalization_share_gain_budget_and_pcm():
    event = DiscreteStrikeEvent(1 / SR, 0.01)
    obs = CausalSceneObservation(
        "group_impact", 8 / SR, 8, 1,
        power_w_48k=np.full(8, 1.0e-5), events=[event])
    pressure = np.array([0.0, 0.01, -0.02, 0.03, 0.0, 0.0, 0.0, 0.0])
    renderer = PressureBudgetMixin()
    token = active_listener.set(None)
    try:
        mono, _ = renderer._finalize_pressure(pressure, obs)
        listener, _ = renderer._finalize_listener_pcm(
            mono.astype(float), obs)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(listener, mono)
    assert mono.dtype == np.float32
    assert np.all(np.isfinite(mono))


def test_listener_pcm_is_not_regained_or_limited_before_delivery_clip():
    obs = CausalSceneObservation(
        "group_impact", 8 / SR, 8, 1,
        power_w_48k=np.zeros(8), events=[])
    pcm = np.array([-2.0, -0.25, 0.0, 0.5, 2.0, 0.0, 0.0, 0.0])
    original = pcm.copy()
    token = active_listener.set(object())
    try:
        actual, meta = PressureBudgetMixin()._finalize_listener_pcm(pcm, obs)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(actual, np.clip(pcm, -1.0, 1.0))
    np.testing.assert_array_equal(pcm, original)
    assert actual.dtype == np.float32
    assert meta["pressure_budget"]["clipped"]
    assert meta["pressure_budget"]["listener_credit_work_j"] == 0.0


@pytest.mark.parametrize("listener,expected", [
    (None, np.array([-1.0, 0.25, -0.5, 1.0], dtype=np.float32)),
    (object(), np.array([-2.0, 0.25, -0.5, 1.0], dtype=np.float32)),
])
def test_guided_measured_power_rigid_audio_is_linear(
        listener, expected, monkeypatch):
    audio = np.array([-2.0, 0.25, -0.5, 1.0]) / GLOBAL_MIC_GAIN
    original = audio.copy()
    state = SimpleNamespace(
        n=4, power=np.zeros(0), guided=True, measured_power=True,
        audio=audio, rail={})

    class _Renderer(PressureBudgetMixin):
        def _contact_credit(self, obs):
            raise AssertionError("contact credit must not limit pressure")

        def _budget_pressure(self, pressure, credit):
            raise AssertionError("pressure limiter must not run")

    monkeypatch.setattr(finalize, "_contact_meta", lambda state: {})
    token = active_listener.set(listener)
    try:
        pcm, meta = finalize._stage_contact_finalize(_Renderer(), state)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(pcm, expected)
    np.testing.assert_array_equal(state.audio, original)
    assert meta == {}


@pytest.mark.parametrize("stage", [
    mechanisms._stage_joint_families,
    mechanisms._stage_joint_finalize,
    joint_render._stage_joint_setup,
    joint_render._stage_joint_beams,
    slide_mixin.SlideMixin._principled_slide,
    slide_spatial.spatial_slide,
    SoftMixin._render_soft_deform_fracture,
])
def test_synthesis_stages_have_no_pre_delivery_pressure_limiter(stage):
    source = inspect.getsource(stage)
    assert "_budget_pressure" not in source
    assert "limit_deformation_work" not in source
    assert "tanh" not in source


@pytest.mark.parametrize("listener,expected", [
    (None, np.array([-1.0, 0.5, -1.0, 1.0], dtype=np.float32)),
    (object(), np.array([-2.0, 0.5, -2.0, 1.0], dtype=np.float32)),
])
def test_joint_special_finalize_clips_only_mono_delivery(
        listener, expected):
    n = 4
    state = SimpleNamespace(
        sub="spring_latch", statistical=[], events=[], n=n,
        y=np.array([-2.0, 0.5, -2.0, 1.0]) / GLOBAL_MIC_GAIN,
        bank=SimpleNamespace(frequency_hz=np.zeros(0)),
        obs=SimpleNamespace(
            power_w_48k=np.zeros(n), events=[], specimen_dims_m=None),
        mass=1.0, moving=object(), wall=object())

    class _Renderer(PressureBudgetMixin):
        def _render_modal_impacts(self, *args):
            return np.zeros(n)

    token = active_listener.set(listener)
    try:
        with pytest.raises(StageFinished) as finished:
            mechanisms._stage_joint_finalize(_Renderer(), state)
    finally:
        active_listener.reset(token)
    np.testing.assert_array_equal(finished.value.result[0], expected)

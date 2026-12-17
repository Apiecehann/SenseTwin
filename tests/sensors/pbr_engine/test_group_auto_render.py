"""Render forwarding keeps automatic evidence explicit and typed."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import group_cases as cases
from fixtures import make_renderer
from sensetwin.sensors.audio.pbr_engine.core.contact_force import (
    MeasuredContactPreload,
)
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    CausalSceneObservation,
    DiscreteStrikeEvent,
)
from sensetwin.sensors.audio.pbr_engine.physics.group import GroupObjectFrame
from sensetwin.sensors.audio.pbr_engine.render import group_timeline


def _observation(**fields):
    return CausalSceneObservation(
        "impact", 0.1, 16, 1,
        group_objects=(cases.member("A"),), contact_mu=0.35, **fields,
    )


def test_new_observation_fields_default_empty_and_manual():
    observation = _observation()
    assert observation.group_object_frames == ()
    assert observation.group_supports == ()
    assert observation.group_support_preloads == ()
    assert observation.group_auto_measured is False


def test_auto_render_requires_event_frames():
    with pytest.raises(ValueError, match="require"):
        group_timeline._validated_fields(
            _observation(group_auto_measured=True))


def test_render_forwards_all_automatic_fields(monkeypatch):
    objects = _observation().group_objects
    observation = _observation(
        group_auto_measured=True,
        group_object_frames=(GroupObjectFrame(0.0, objects),),
    )
    captured = {}
    timeline = SimpleNamespace(
        intervals=(),
        diagnostics=SimpleNamespace(
            n_intervals=0, n_groups=0, n_events=0, filtered_events=0,
            sliding_groups=(), unevaluated_statics_groups=(),
            max_force_residual_n=0.0, max_moment_residual_nm=0.0),
    )

    def compile_timeline(*args, **kwargs):
        captured.update(kwargs)
        return timeline

    class Renderer:
        def _finalize_pressure(self, audio, obs):
            return audio.astype(np.float32), {}

    monkeypatch.setattr(group_timeline, "compile_group_timeline",
                        compile_timeline)
    pcm, _ = group_timeline.render_group_timeline(Renderer(), observation)
    assert np.all(pcm == 0.0)
    assert captured["object_frames"] == observation.group_object_frames
    assert captured["supports"] == observation.group_supports
    assert captured["support_preloads"] == observation.group_support_preloads
    assert captured["auto_measured"] is True
    assert captured["friction"] == observation.contact_mu


def test_automatic_timeline_renders_finite_audio():
    objects = (cases.member("bench", cases.plate_scene()), cases.member("A"))
    event = DiscreteStrikeEvent(
        0.01, 0.001, contact=cases.strike(
            "bench.plate.p0", "A.block.p0", time_s=0.01))
    preload = MeasuredContactPreload(
        "bench.plate.p0", "A.block.p0", (0.0, 0.0, 0.0),
        (0.0, 0.0, -1.0), (0.0, 0.0, -0.005),
        (0.0, 0.0, 0.0), 0.001, 0.009, 0.01,
    )
    observation = CausalSceneObservation(
        "impact", 0.1, 4800, 1,
        group_objects=objects,
        group_holds=(cases.hold("bench.plate.p0", "A.block.p0",
                                duration_s=0.1),),
        group_preloads=(preload,), events=(event,),
        group_object_frames=(GroupObjectFrame(0.01, objects),),
        group_auto_measured=True,
        contact_mu=0.35,
    )
    pcm, metadata = group_timeline.render_group_timeline(
        make_renderer(), observation)
    assert np.all(np.isfinite(pcm))
    assert metadata["events"] == 1

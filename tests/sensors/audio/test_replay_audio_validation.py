"""Replay rejects invalid or non-exciting event-only evidence."""
from __future__ import annotations

import pytest

from sensetwin.learning.visualization import replay_audio
from sensetwin.sensors.audio.pbr_engine.core.observation import (
    DiscreteStrikeEvent,
)
from tests.sensors.audio.test_replay_audio import (
    FakeRenderer, observation, recording,
)


@pytest.mark.parametrize("time_s,energy", (
    (0.025, 0.0),
    (0.025, float("nan")),
    (0.025, -0.1),
    (-0.025, 0.1),
    (2.0, 0.1),
))
def test_event_only_evidence_must_be_finite_and_exciting(
        tmp_path, time_s, energy):
    source = observation()
    source.events = [DiscreteStrikeEvent(time_s, energy)]
    renderer = FakeRenderer()
    out = tmp_path / "invalid.wav"
    with pytest.raises(ValueError, match="no finite excitation"):
        replay_audio.render_replay_audio(
            recording(), source, out, renderer=renderer)
    assert renderer.observations == []
    assert not out.exists()

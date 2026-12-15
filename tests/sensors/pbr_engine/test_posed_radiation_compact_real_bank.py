"""Real-bank regression for compact projection across bridged safe seams."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sensetwin.learning.visualization import replay_audio
from sensetwin.sensors.audio.automatic_contact_apply import (
    apply_automatic_contacts,
)
from sensetwin.sensors.audio.automatic_contact_io import load_automatic_contacts
from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_radiation, posed_static_track,
)
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    build_listener_track,
)
from sensetwin.sensors.audio.pbr_engine.render.prepared import (
    prepare_source_plan,
)
from test_radiation_track_device import cuda_runtime

ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = ROOT / "outputs/sonic_collide_uniform_pbr_upright/audio"


@pytest.fixture(scope="module")
def real_bank():
    if not (ARTIFACTS / "audio_observation.npz").is_file():
        pytest.skip("real uniform benchmark artifacts are unavailable")
    observation, world = replay_audio.load_observation_artifact(
        ARTIFACTS / "audio_observation.npz")
    automatic = load_automatic_contacts(ARTIFACTS / "automatic_contacts.npz")
    applied, _ = apply_automatic_contacts(observation, automatic, world=world)
    renderer = replay_audio._renderer(replay_audio._native_path(None))
    plan = prepare_source_plan(renderer, applied)
    if plan is None:
        pytest.skip("real uniform benchmark has no prepared source plan")
    try:
        bank = plan.prepared.sources[0].banks[0].bank
        track = build_listener_track(
            applied.microphones, applied.microphone_frames, applied.n_samples,
            applied.duration_s, acoustic_frame=applied.acoustic_frame)
        yield bank, track.contexts[0]
    finally:
        plan.close()


def test_real_dense_seam_window_matches_legacy(real_bank, monkeypatch):
    bank, listener = real_bank
    start, stop = 254401, 284825
    source = bank.radiation_source
    poses = tuple(track[start:stop] for track in source.poses)
    source = replace(source, poses=poses)
    count = stop - start
    receiver = listener.positions[0]
    positions = np.broadcast_to(receiver, (count, 3))

    def receiver_at(times):
        return np.broadcast_to(receiver, np.shape(times) + (3,))

    plan = posed_static_track.fixed_track_plan(
        poses[0], receiver, source.base.apertures[0],
        source.base.frequencies, 48000.0)
    assert np.any(plan[1] & ~plan[4])
    with monkeypatch.context() as patch:
        patch.setattr(posed_radiation, "supported_track_geometry",
                      lambda *args, **kwargs: None)
        expected = source.gain_track(positions, receiver_at, 48000.0)
    actual = source.gain_track(positions, receiver_at, 48000.0)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)

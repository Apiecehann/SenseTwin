"""Real-shaped component seams submit once and retain serial gain parity."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_radiation,
    radiation_batch,
    radiation_track_device,
    radiation_track_wrappers,
    radiation_warp,
    radiation_warp_batch,
)
from test_moving_geometry_warp import numpy_moving_geometry
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import SurfaceAperture


def _problem(moving=False):
    frequencies = np.asarray([180.0, 360.0, 720.0])
    random = np.random.default_rng(17021)
    points = np.column_stack((
        np.linspace(-0.08, 0.08, 19), np.sin(np.arange(19)) * 0.01,
        np.zeros(19)))
    apertures = tuple(SurfaceAperture(
        points, np.linspace(0.01, 0.04, 19),
        [(float(value), 0.4 + 0.1 * index) for index, value in enumerate(
            frequencies)],
        lambda index, values: 1.0 + index * values[:, 0])
        for _ in range(6))
    blocks = tuple(random.normal(size=(3, 3))
                   + 1j * random.normal(size=(3, 3)) for _ in apertures)
    base = AssemblyRadiationSource(
        apertures=apertures, offsets={}, blocks=blocks, frequencies=frequencies,
        fallback_amplitudes=(np.zeros(3),) * 6, anchors=(None,) * 6,
        mode_count=3, scale=np.asarray([0.5, 1.25, 2.0]))
    count = 320
    poses = np.tile(np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                    (6, count, 1))
    for component in range(6):
        for seam in range(1, 4):
            start = component * 7 + seam * 80
            poses[component, start:, 0] = 0.001 * (component + seam)
    receivers = np.broadcast_to([0.31, -0.17, 0.94], (count, 3)).copy()
    times = np.arange(count) / 1000.0
    if moving:
        receivers[:, 0] += 0.05 * times

    def receiver_at(values):
        values = np.asarray(values)
        delta = 0.05 * values if moving else np.zeros_like(values)
        return np.column_stack((
            receivers[0, 0] + delta, np.full_like(values, receivers[0, 1]),
            np.full_like(values, receivers[0, 2])))

    return PosedRadiationSource(base, poses), receivers, receiver_at, times


@pytest.mark.parametrize("moving", [False, True])
def test_component_seams_use_one_submission_and_match_serial(
        monkeypatch, moving):
    source, receivers, receiver_at, times = _problem(moving)
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    monkeypatch.setattr(radiation_track_device, "project_moving_surface",
                        lambda *args, **kwargs: None)
    with monkeypatch.context() as serial:
        serial.setattr(posed_radiation, "batch_gain_component",
                       lambda *args: None)
        with numpy_moving_geometry():
            expected = source.gain_track(receivers, receiver_at, 1000.0)
    calls = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        calls.append(len(tasks))
        return original(tasks, **kwargs)

    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    repeated = source.gain_track(receivers, receiver_at, 1000.0)
    assert len(calls) == 2
    assert calls[0] >= len(source.base.apertures)
    if not moving:
        assert calls[0] > len(source.base.apertures)
    assert calls[1] == calls[0]
    assert actual.shape == (source.mode_count, len(times))
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    np.testing.assert_array_equal(actual, repeated)


def test_unsupported_component_leaves_keep_legacy_projection(monkeypatch):
    source, receivers, receiver_at, _times = _problem()
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    monkeypatch.setattr(radiation_track_wrappers, "component_track_tasks",
                        lambda *args, **kwargs: None)
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    assert actual.shape == (source.mode_count, len(receivers))
    assert np.all(np.isfinite(actual))


def test_top_level_posed_apertures_keep_local_frame_and_batch(monkeypatch):
    source, receivers, receiver_at, _times = _problem()
    rotation = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0],
                           [0.0, 0.0, 1.0]])
    translation = np.asarray([0.2, -0.1, 0.05])
    apertures = tuple(PosedAperture(
        aperture, rotation, translation, receivers[0],
        source.base.frequencies) for aperture in source.base.apertures)
    base = replace(source.base, apertures=apertures)
    source = PosedRadiationSource(base, source.poses)
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    with monkeypatch.context() as serial:
        serial.setattr(posed_radiation, "batch_gain_component",
                       lambda *args: None)
        expected = source.gain_track(receivers, receiver_at, 1000.0)
    calls = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        calls.append(len(tasks))
        return original(tasks, **kwargs)

    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    assert len(calls) == 1
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_component_batch_auto_failure_is_not_silent(monkeypatch):
    source, receivers, receiver_at, _times = _problem()
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)

    def unavailable(_tasks):
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setattr(radiation_warp_batch, "_run_window", unavailable)
    with pytest.raises(RuntimeError, match="backend=warp"):
        source.gain_track(receivers, receiver_at, 1000.0)


class _Sink:
    def write_event(self, _event):
        pass

    def write_chunk(self, _chunk):
        pass


def _real_window_audio(monkeypatch):
    artifacts = (Path(__file__).resolve().parents[3]
                 / "outputs/sonic_collide_uniform_pbr_upright_v3/audio")
    if not (artifacts / "automatic_contacts.npz").is_file():
        pytest.skip("real v3 artifacts are unavailable")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from sensetwin.sensors.audio import automatic_contact_apply  # noqa: F401
    from sensetwin.sensors.audio.automatic_contact_io import (
        open_automatic_contacts,
    )
    from sensetwin.sensors.audio.automatic_contact_stream import (
        ContactBatchReader, WindowReader,
    )
    from sensetwin.sensors.audio.automatic_contact_apply_stream import (
        StreamingApplyTransformer,
    )
    from sensetwin.learning.visualization.observation_reader import (
        ObservationReader,
    )
    from sensetwin.sensors.audio.pbr_engine.render.session import RenderSession
    from sensetwin.sensors.audio.pbr_engine.render.statistical_session import (
        without_structural_friction,
    )
    from sensetwin.sensors.audio.pbr_engine.physics import radiation_batch_cache
    from scripts.benchmark_sonic_collide_render import streaming_renderer

    contacts = open_automatic_contacts(artifacts / "automatic_contacts.npz")
    windows = WindowReader(ContactBatchReader(contacts.iter_batches),
                           core_s=1, pre_roll_s=2, tail_s=4, max_batches=256)
    windows.cfg, windows.manifest = contacts.cfg, contacts.manifest
    observations = ObservationReader(
        artifacts / "audio_observation.npz", core_s=1, pre_roll_s=2, tail_s=4)
    transformer = StreamingApplyTransformer(
        observations, windows, _Sink(), _Sink())
    applied = next(window for index, window in enumerate(
        transformer.iter_windows()) if index == 14)
    calls = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        calls.append(len(tasks))
        return original(tasks, **kwargs)

    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    radiation_batch_cache.clear_cache()
    root = Path(__file__).resolve().parents[3]
    session = RenderSession(streaming_renderer(root), root / "unused.wav",
                            channels=2)
    session.bilateral_modal = True
    session.statistical_friction = False
    session.seek(672000, state={})
    observation = without_structural_friction(session, applied.observation)
    try:
        audio = session.render_window(
            observation, 672000, pre_roll_samples=96000, core_count=48000)
    finally:
        session.stop()
        observations.close()
    return audio, calls


@pytest.mark.gpu
@pytest.mark.serial
def test_real_v3_window_keeps_pcm_and_constant_submission_count(monkeypatch):
    audio, calls = _real_window_audio(monkeypatch)
    assert audio.shape == (2, 48000)
    assert len(calls) == 86
    assert sum(calls) == 8886
    digest = hashlib.sha256(np.ascontiguousarray(audio, "<f8").tobytes())
    assert digest.hexdigest() == (
        "ba326240affd661eb8c196b8ee752b2c1da9e7fd88c9798d733f66500a763b6d")
    pcm = np.asarray(np.clip(np.rint(audio * 32767), -32768, 32767), "<i2")
    assert [hashlib.sha256(np.ascontiguousarray(channel).tobytes()).hexdigest()
             for channel in pcm] == [
        "aaad2acdfea08bec27049fe661a64d76908a0f35ec755d30b87ba18111b2bd62",
        "6c07b0ffe9895fd02f57c2d7718c20d5dbb3d8f4b562aa9b41015805491d8277",
    ]

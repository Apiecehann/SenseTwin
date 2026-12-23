"""Real-shaped component seams submit once and retain serial gain parity."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import sysconfig

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_radiation,
    radiation_batch,
    radiation_batch_cache,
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
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)


def _component_poses(count):
    poses = np.tile(np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
                    (6, count, 1))
    for component in range(6):
        for seam in range(1, 4):
            start = component * 7 + seam * 80
            poses[component, start:, 0] = 0.001 * (component + seam)
    return poses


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
        apertures=apertures, offsets={}, blocks=blocks,
        frequencies=frequencies,
        fallback_amplitudes=(np.zeros(3),) * 6, anchors=(None,) * 6,
        mode_count=3, scale=np.asarray([0.5, 1.25, 2.0]))
    count = 320
    poses = _component_poses(count)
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


def _current_window(tmp_path):
    import test_automatic_contact_end_to_end as capture
    from test_prepared_group import _with_listeners

    batches = tuple(capture._batch(i, empty=i == 0) for i in range(16))
    artifact = capture._artifact(tmp_path, capture._cfg(), batches)
    objects = (
        capture.cases.member("bench", capture.cases.plate_scene()),
        capture.cases.member("A", capture.cases.port_scene()),
    )
    event = capture._event("bench.plate.p0", "A.plate.p0")
    obs = capture._observation(objects, event)
    obs = replace(obs, duration_s=1.0, n_samples=48000,
                  power_w_48k=np.ones(48000))
    applied, _ = capture.apply_automatic_contact_window(obs, artifact)
    frame = applied.group_object_frames[0]
    frames = tuple(_moved_frame(frame, i) for i in range(16))
    return _with_listeners(replace(applied, group_object_frames=frames))


def _moved_frame(frame, index):
    shift = (index // 2) * 0.001
    pose = replace(frame.objects[0].pose, position=(shift, 0.0, 0.0))
    objects = tuple(replace(obj, pose=pose) for obj in frame.objects)
    return replace(frame, time_s=frame.time_s + 0.01 * index, objects=objects)


def _capture_pressure(monkeypatch, renderer):
    from sensetwin.sensors.audio.pbr_engine.render.listener import (
        active_listener,
    )

    channels = {}
    finalize = renderer._finalize_pressure

    def capture(pressure, obs):
        listener = active_listener.get()
        if listener is not None:
            channels[listener.spec.id] = pressure.copy()
        return finalize(pressure, obs)

    monkeypatch.setattr(renderer, "_finalize_pressure", capture)
    return channels


@pytest.mark.gpu
@pytest.mark.serial
def test_current_window_keeps_pcm_and_constant_submission_count(
        monkeypatch, tmp_path):
    from fixtures import make_renderer
    from audio_metrics import playback
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from sensetwin.sensors.audio.pbr_engine.physics.graph import cache

    cache.clear_cache()
    observation = _current_window(tmp_path)
    calls = []
    original = radiation_batch.execute_window

    def capture(tasks, **kwargs):
        calls.append(len(tasks))
        values = original(tasks, **kwargs)
        bare = [dict(task, output=None) for task in tasks]
        reference = original(bare, backend="numpy")
        for actual, expected in zip(values, reference, strict=True):
            np.testing.assert_allclose(
                actual, expected, rtol=3e-13, atol=3e-14)
        return values

    monkeypatch.setattr(radiation_batch, "execute_window", capture)
    radiation_batch_cache.clear_cache()
    renderer = make_renderer()
    channels = _capture_pressure(monkeypatch, renderer)
    pressure, _ = renderer.render_stream_window(observation)
    assert pressure.shape == (2, 48000)
    # Two four-part apertures, then their shared power calculation.
    # Both microphones read both plates once across all sixteen frames.
    assert calls == [4, 4, 10] + [4, 4] * len(observation.microphones)
    raw = np.stack([channels[mic.id] for mic in observation.microphones])
    assert pressure.dtype == np.float32
    np.testing.assert_array_equal(pressure, raw.astype(np.float32))
    # Historical playback applied gain before rounding to float32.
    audio = playback(raw).astype(np.float32)
    _check_playback(audio, original, monkeypatch, observation)


def _check_playback(audio, original, monkeypatch, observation):
    from audio_metrics import playback
    from fixtures import make_renderer
    from sensetwin.sensors.audio.pbr_engine.physics.graph import cache

    def cpu(tasks, **kwargs):
        return original(tasks, backend="numpy")

    cache.clear_cache()
    radiation_batch_cache.clear_cache()
    monkeypatch.setattr(radiation_batch, "execute_window", cpu)
    renderer = make_renderer()
    channels = _capture_pressure(monkeypatch, renderer)
    renderer.render_stream_window(observation)
    raw = np.stack([channels[mic.id] for mic in observation.microphones])
    expected = playback(raw).astype(np.float32)
    np.testing.assert_allclose(
        audio, expected, rtol=0., atol=np.finfo(float).eps)
    np.testing.assert_array_equal(
        np.rint(audio * 32767), np.rint(expected * 32767))
    digest = hashlib.sha256(np.ascontiguousarray(audio, "<f8").tobytes())
    if sysconfig.get_platform() == "win-amd64":
        assert digest.hexdigest() == (
            "df33e489e11ad0b157ac52a9a5cf5435f128b988a655d94669f2af35a01ce7db"
        )
    pcm = np.asarray(np.clip(np.rint(audio * 32767), -32768, 32767), "<i2")
    assert [hashlib.sha256(np.ascontiguousarray(channel).tobytes()).hexdigest()
             for channel in pcm] == [
        "9051b120bf297c28b081e8589e086309ee030d926bef1616e03487ec4017025a",
        "1ca70a8482dd0ec8d85b4977f35cc1522bfd1ed44bf6142909c5d18abceaf4e2",
    ]

"""Share one causal PBR session across policy and recording reads."""

from __future__ import annotations

from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.audio.audio_pose import resolve_audio_poses


def _sensor(env, name):
    sensor = env.scene[audio_entity_name(name)]
    cfg = sensor.cfg
    sensor.set_pose_w(resolve_audio_poses(
        env, bind=cfg.bind, pos=cfg.pos, rot=cfg.rot))
    return sensor


def _observer(env):
    if type(env.cfg).__module__ != "sensetwin.envs.audio_motion.collide":
        raise ValueError("online PBR requires a scene acoustic observer")
    if env.num_envs != 1:
        raise ValueError("Sonic Collide PBR requires one world")
    from .audio_motion.acceptance_audio import AcceptanceAudioObserver
    return AcceptanceAudioObserver(env)


def prepare_online_audio(env):
    """Bind scene geometry before the first solved contact interval."""
    runtime = getattr(env, "_automatic_contact_runtime", None)
    if runtime is None:
        return
    if runtime.live_audio is not None:
        _catch_up(env, runtime)
        return
    _start_observed(env, runtime)


def _start_observed(env, runtime):
    names = getattr(env.cfg.sensors, "audio_observe", ())
    if names:
        _start(env, runtime)


def _catch_up(env, runtime):
    live = runtime.live_audio
    if live.index + 1 < runtime.sample_index:
        online_sensor(env, live.observer.mics[0].id)


def _start(env, runtime):
    from sensetwin.sensors.audio.online_pbr import OnlinePBR
    observer = _observer(env)
    sensors = tuple(_sensor(env, mic.id) for mic in observer.mics)
    seed = getattr(env.cfg, "seed", None) or 0
    runtime.live_audio = OnlinePBR(observer, sensors, seed)


def online_sensor(env, source):
    preview = getattr(env, "_preview_audio", None)
    if preview is not None:
        return preview.read(env, _sensor(env, source))
    return _automatic_sensor(env, source)


def _automatic_sensor(env, source):
    runtime = getattr(env, "_automatic_contact_runtime", None)
    if runtime is None:
        raise RuntimeError("online audio requires PBR contact evidence")
    if runtime.live_audio is None:
        _start(env, runtime)
    _publish(env, runtime)
    return env.scene[audio_entity_name(source)]


def _publish(env, runtime):
    session = runtime.live_audio
    for mic in session.observer.mics:
        _sensor(env, mic.id)
    if getattr(runtime, "sample_index", None) == 0:
        session.publish_initial()
    else:
        session.advance(runtime.live_batch())


def audio_source_sensed(env, source, timing):
    """Recording consumes the same patch as policy inference."""
    sensor = online_sensor(env, source)
    return {
        "values": sensor.frames_mel(),
        "timing": timing.copy(),
        "pose": sensor.pose_w(),
    }

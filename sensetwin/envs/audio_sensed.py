"""Recording-side consumption of the explicit device-audio coordinator."""
from __future__ import annotations

from typing import Any

from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sim.audio.host import audio_host_view

__all__ = ["audio_source_sensed", "capture_automatic_audio"]


def capture_automatic_audio(env: Any, now: float) -> None:
    """Keep the existing pre-ingest automatic-contact capture ordering."""
    capture = getattr(env, "capture_automatic_contacts", None)
    if capture is not None:
        duration = float(env.cfg.sim.dt) * float(env.cfg.decimation)
        capture(now, duration)


def audio_source_sensed(
    env: Any, source: str, timing
) -> dict[str, Any]:
    """Convert the cached device view only at the recording boundary."""
    runtime = env._audio_source_runtime
    sensor = env.scene[audio_entity_name(source)]
    return {
        "values": audio_host_view(runtime),
        "timing": timing.copy(),
        "pose": sensor.pose_w(),
    }

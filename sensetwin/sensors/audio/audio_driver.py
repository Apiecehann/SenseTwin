"""Contact-driver export, acoustic profiles and diagnostic rendering."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
# Compatibility re-exports; source-stage ownership lives in sim.audio.
from sensetwin.sim.audio.materials import (
    MATERIAL_PROFILES as MATERIAL_PROFILES,
    material_spectrum as material_spectrum,
    mel_center_freqs as mel_center_freqs,
)
@dataclass
class AudioSensorData:
    """Latest causal acoustic observation tensors."""
    mel_patch: np.ndarray | None = None
    force_n: np.ndarray | None = None
    speed_m_s: np.ndarray | None = None
    impulse_j: np.ndarray | None = None
    activity: np.ndarray | None = None
def reset_sensor_traces(sensor: Any, env_mask=None) -> None:
    """Clear selected contact, microphone and diagnostic episode state."""
    count = int(sensor._num_envs)
    mask = trace_mask(env_mask, count)
    if mask.all():
        sensor._prev_time = -1.0
    _fill_selected(sensor._prev_force, mask, 0.0)
    _fill_selected(sensor._energy_env, mask, 0.0)
    _fill_selected(sensor._mel_ring, mask, -8.0)
    for index in np.flatnonzero(mask):
        sensor._traces[int(index)] = empty_audio_trace()
        _close_trace_spool(sensor, int(index))
def trace_mask(env_mask, count: int) -> np.ndarray:
    """Validate a reset/capture mask against the environment batch."""
    if env_mask is None:
        return np.ones((count,), dtype=bool)
    import torch
    if isinstance(env_mask, torch.Tensor):
        env_mask = env_mask.detach().cpu().numpy()
    mask = np.asarray(env_mask, dtype=bool)
    if mask.shape != (count,):
        raise ValueError("env_mask has an invalid shape")
    return mask
def _fill_selected(value, mask, fill: float) -> None:
    if value is not None:
        value[mask] = fill
def _close_trace_spool(sensor: Any, index: int) -> None:
    spool = sensor._trace_spools[index]
    sensor._trace_spools[index] = None
    sensor._trace_seq[index] = 0
    if spool is not None:
        spool.close()
def empty_audio_trace() -> dict[str, list[Any]]:
    """Return one empty aligned contact/microphone trace."""
    return {
        "times": [], "force_n": [], "speed_m_s": [],
        "activity": [], "fill_fraction": [], "impulse_times": [],
        "impulse_energy_j": [], "mic_pose": [],
    }
def record_trace(
    sensor: Any,
    index: int,
    time_s: float,
    force: np.ndarray,
    speed: np.ndarray,
    activity: np.ndarray,
    fill: np.ndarray,
    impulse_mask: np.ndarray,
    impulse_energy: np.ndarray,
    pose: np.ndarray,
) -> None:
    """Append aligned contact and microphone samples for one environment."""
    if not sensor._trace_mask[index]:
        return
    if sensor._trace_spool_factory is not None:
        _append_trace_record(sensor, index, time_s, force, speed, activity,
                             fill, impulse_mask, impulse_energy, pose)
        return
    trace = sensor._traces[index]
    trace["times"].append(float(time_s))
    trace["force_n"].append(float(force[index]))
    trace["speed_m_s"].append(float(speed[index]))
    trace["activity"].append(float(activity[index]))
    trace["fill_fraction"].append(float(fill[index]))
    trace["mic_pose"].append(pose[index].tolist())
    if bool(impulse_mask[index]):
        trace["impulse_times"].append(float(time_s))
        trace["impulse_energy_j"].append(float(impulse_energy[index]))
def _append_trace_record(sensor, index, time_s, force, speed, activity, fill,
                         impulse_mask, impulse_energy, pose) -> None:
    if sensor._trace_spools[index] is None:
        sensor._trace_spools[index] = sensor._trace_spool_factory(index)
    impulse = bool(impulse_mask[index])
    fields = {
        "env": index, "time_s": float(time_s), "force_n": float(force[index]),
        "speed_m_s": float(speed[index]), "activity": float(activity[index]),
        "fill_fraction": float(fill[index]), "mic_pose": pose[index].tolist(),
        "impulse": impulse,
        "impulse_energy_j": float(impulse_energy[index]) if impulse else None,
    }
    record = sensor._trace_record_factory(
        "audio.contact_driver", fields, seq=sensor._trace_seq[index])
    sensor._trace_seq[index] += 1
    sensor._trace_spools[index].append(record)
def save_contact_driver(
    sensor: Any,
    path: str | Path,
    *,
    env: int = 0,
    task_id: str = "osl_lab_real2sim",
    duration_s: float | None = None,
) -> Path:
    """Write WorldSonus telemetry with aligned microphone-pose samples."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    index = int(env)
    if not _has_trace(sensor, index):
        sensor.pose_w()
        raise RuntimeError("audio trace capture was not enabled")
    tr = _trace_for_save(sensor, index)
    times = _relative_times(tr)
    duration = duration_s
    if duration is None:
        duration = max(float(times[-1]) + 1.0 / 30.0, 0.2)
    meta = {
        "task_id": str(task_id),
        "material": str(sensor.cfg.audio_material),
        "mechanism": str(sensor.cfg.audio_mechanism),
        "prompt": str(sensor.cfg.audio_prompt),
        "sample_rate": int(sensor.cfg.sample_rate),
        "mass_kg": 0.22,
        "damping_scale": 1.0,
    }
    poses = np.asarray(
        tr.get("mic_pose") or [sensor.pose_w()[int(env)]], dtype=np.float64
    )
    np.savez_compressed(
        p,
        times=times,
        force_n=np.asarray(tr["force_n"] or [0.0], dtype=np.float64),
        speed_m_s=np.asarray(tr["speed_m_s"] or [0.0], dtype=np.float64),
        activity=np.asarray(tr["activity"] or [0.0], dtype=np.float64),
        fill_fraction=np.asarray(
            tr["fill_fraction"] or [0.0], dtype=np.float64
        ),
        impulse_times=_impulse_times(tr),
        impulse_energy_j=np.asarray(tr["impulse_energy_j"], dtype=np.float64),
        duration_s=np.array([float(duration)], dtype=np.float64),
        audio_meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
        mic_id=np.array(str(sensor.cfg.name)),
        mic_pose=poses,
        mic_bind=np.array(str(sensor.cfg.bind)),
        mic_local_pose=np.array((*sensor.cfg.pos, *sensor.cfg.rot)),
    )
    return p
def _has_trace(sensor: Any, index: int) -> bool:
    return (sensor._trace_mask[index]
            or sensor._trace_spools[index] is not None
            or bool(sensor._traces[index]["times"]))


def _trace_for_save(sensor: Any, index: int) -> dict[str, list[Any]]:
    spool = sensor._trace_spools[index]
    if spool is None:
        return sensor._traces[index]
    _close_trace_spool(sensor, index)
    spool.validate()
    trace = empty_audio_trace()
    for chunk in _spool_manifest(spool):
        _read_trace_chunk(spool, chunk, index, trace)
    return trace
def _spool_manifest(spool: Any):
    with (spool.root / "manifest.jsonl").open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        if not header.get("complete"):
            raise RuntimeError("audio trace artifact is incomplete")
        for line in stream:
            yield json.loads(line)
def _read_trace_chunk(spool, chunk, index, trace) -> None:
    with (spool.root / chunk["path"]).open(encoding="utf-8") as stream:
        for line in stream:
            fields = json.loads(line)
            if fields["env"] == index:
                _append_trace_fields(trace, fields)
def _append_trace_fields(trace, fields) -> None:
    trace["times"].append(fields["time_s"])
    for name in ("force_n", "speed_m_s", "activity", "fill_fraction"):
        trace[name].append(fields[name])
    trace["mic_pose"].append(fields["mic_pose"])
    if fields["impulse"]:
        trace["impulse_times"].append(fields["time_s"])
        trace["impulse_energy_j"].append(fields["impulse_energy_j"])
def _relative_times(trace: dict[str, list[float]]) -> np.ndarray:
    times = np.asarray(trace["times"], dtype=np.float64)
    if times.size == 0:
        return np.array([0.0], dtype=np.float64)
    return times - float(times[0])
def _impulse_times(trace: dict[str, list[float]]) -> np.ndarray:
    impulses = np.asarray(trace["impulse_times"], dtype=np.float64)
    if impulses.size == 0:
        return np.zeros((0,), dtype=np.float64)
    return impulses - float(np.asarray(trace["times"])[0])
def render_audio_diagnostic(
    times: np.ndarray,
    force_n: np.ndarray,
    mel_history: np.ndarray,
    *,
    wav_mono: np.ndarray | None = None,
    sample_rate: int = 48000,
    title: str = "Contact Force + Causal Audio / WorldSonus 48 kHz",
    out_path: str | Path | None = None,
) -> np.ndarray:
    """Render contact force, optional waveform and Log-Mel diagnostics."""
    from PIL import Image, ImageDraw
    from sensetwin.sensors.tactile.tactile_viz import turbo_depth_rgb
    w, h = 920, 420
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 30], fill=(236, 240, 246))
    draw.text((12, 8), title, fill=(22, 32, 48))
    x0, x1 = 48, w - 20
    _force_panel(draw, times, force_n, x0, x1, 44, 176)
    if wav_mono is not None and len(wav_mono) > 100:
        wy0, wy1 = 190, 278
        _wave_panel(draw, wav_mono, x0, x1, wy0, wy1)
        my0, my1 = 290, h - 16
    else:
        my0, my1 = 192, h - 16
    _mel_panel(draw, mel_history, x0, x1, my0, my1, turbo_depth_rgb, img)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        img.save(p)
    return np.asarray(img, dtype=np.uint8)
def _force_panel(draw: Any, times: Any, force: Any, x0: int, x1: int,
                 y0: int, y1: int) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255),
                   outline=(200, 210, 224))
    values = np.asarray(force, dtype=np.float32)
    if len(values) < 2:
        return
    peak = max(float(values.max()), 1.0)
    points = []
    for index, value in enumerate(values):
        px = x0 + int((x1 - x0) * index / max(len(values) - 1, 1))
        py = y1 - 8 - int((y1 - y0 - 16) * (value / peak))
        points.append((px, py))
    draw.line(points, fill=(37, 99, 235), width=2)
    label = f"Newton Contact Force (peak={float(values.max()):.2f} N)"
    draw.text((x0 + 8, y0 + 6), label, fill=(37, 99, 235))
def _wave_panel(draw: Any, wav: Any, x0: int, x1: int,
                y0: int, y1: int) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=(255, 255, 255),
                   outline=(200, 210, 224))
    mid = (y0 + y1) // 2
    bins = x1 - x0
    step = max(1, len(wav) // bins)
    peak = max(float(np.abs(wav).max()), 1e-4)
    for bx in range(bins):
        segment = wav[bx * step:(bx + 1) * step]
        if segment.size == 0:
            continue
        scale = (y1 - y0 - 10) * 0.5 / peak
        hi = int(float(segment.max()) * scale)
        lo = int(float(segment.min()) * scale)
        draw.line([(x0 + bx, mid - hi), (x0 + bx, mid - lo)],
                  fill=(16, 185, 129), width=1)
    rms = float(np.sqrt(np.mean(np.asarray(wav) ** 2)))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    label = (
        f"WorldSonus 48 kHz Waveform (peak={peak:.2f}, "
        f"rms={rms_db:.1f} dBFS)"
    )
    draw.text((x0 + 8, y0 + 6), label, fill=(5, 150, 105))
def _mel_panel(draw: Any, mel: Any, x0: int, x1: int, y0: int, y1: int,
               colour: Any, img: Any) -> None:
    from PIL import Image
    mel = np.asarray(mel, dtype=np.float32)
    if mel.ndim != 2 or mel.size == 0:
        return
    norm = np.clip((mel + 8.0) / 8.0, 0.0, 1.0)[::-1]
    spec = Image.fromarray(colour(norm)).resize(
        (x1 - x0, y1 - y0), Image.Resampling.BILINEAR
    )
    img.paste(spec, (x0, y0))
    draw.rectangle([x0, y0, x1, y1], outline=(200, 210, 224))
    label = (
        f"Log-Mel Spectrogram ({mel.shape[0]} mels x "
        f"{mel.shape[1]} frames)"
    )
    draw.text((x0 + 8, y0 + 6), label, fill=(255, 255, 255))
